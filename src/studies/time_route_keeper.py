"""Routing through the position groups of a keeper registry: one registry and runner for two designs (config `design`):
`formation`, the first-unit choice of carrier site and layer, and `routing`, the clamps and routes of position groups."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path
import random

from src.core import table
from src.core.stats import bootstrap_ci, estimate
from src.scenarios import keeper_records as K
from src.interventions import EdgeBlock, Patch, PositionSet, Row, capture, run as engine_run
from src.core.answer.candidates import listed_value
from src.methods.controls import dose_random
from src.study.arms import Arm, NATIVE, set_state
from src.study.runner import Study, Unit, run_info, run_study
from src.utils.formats import dumps, read_json
from src.utils.hashing import seeded_key

COLUMNS = {"cell": str, "varying": bool}
EMPTY_CI = {"estimate": None, "ci": None, "n": 0}


def _parse_read(text, u, read, done=True) -> tuple[str | None, str]:
    return listed_value(text, list(K.inventory(u, read)), "badge" if read == "badge" else "name", done)


def keeper_reader(lm, u, read):
    def answer(_, tokens, done):
        text = lm.answer_text(tokens)
        value, cls = _parse_read(text, u, read, done)
        return {"text": text, "done": done, "identity": value.lower() if value is not None else None,
                "relation": cls, "answer_form": "singleton" if value is not None else "empty"}
    return answer


class Keeper:
    """Registries, candidates and states of keeper prompts for one model."""

    def __init__(self, lm, forms, max_new, batch):
        self.lm, self.forms, self.batch, self._max_new = lm, forms, batch, max_new
        self.n, self.dtype, self._memo = len(lm.layers), next(lm.hf_model.parameters()).dtype, {}

    def memo(self, k, f):
        if k not in self._memo:
            self._memo[k] = f()
        return self._memo[k]

    def max_new(self, read) -> int:
        return self._max_new if isinstance(self._max_new, int) else int(self._max_new[read])

    def reg(self, u, key, read, site=None) -> dict:
        prefix = (self.forms.get(read) or {}).get("prefix") or K.PREFIX[read]
        reg = self.memo(("reg", u["unit"], key, read, prefix), lambda: K.registry(self.lm, u, key, read, prefix))
        return reg if site is None else self.memo(("site", u["unit"], key, read, prefix, site), lambda: K.carrier(reg, site))

    def candidates(self, u, read, prompt) -> dict:
        return {v.lower(): self.lm.continuation_ids(prompt, K.emitted_text(v, self.forms[read])) for v in K.inventory(u, read)}

    def native(self, u, key, read, scored=False):
        """Native generation of one prompt (unscored through address, or scored from H)."""
        reg = self.reg(u, key, read)
        g, ids = reg["groups"], reg["input_ids"]
        (r,) = engine_run(self.lm, [Row(score=scored)], prompt=ids, max_new=self.max_new(read),
                          stop_ids=set(self.lm.stop_token_ids), prefix=g["H"][0] if scored else g["c_del"][0] - 1, batch=1,
                          **({"continuations": list(self.candidates(u, read, ids).values()), "score_chunk": 1} if scored else {}))
        return r

    def states(self, prompt, clamp=None):
        patches = [[Patch(l, tuple(clamp[0]), clamp[1][l], "set") for l in range(self.n)]] if clamp else None
        return capture(self.lm, [prompt], list(range(len(prompt))), patches=patches, causal=True)[:, 0].to(self.dtype)


def _match_share(lm, natives, form):
    """Share of native answers [(prompt ids, generated ids, value)] matching `form`'s continuation."""
    stop = set(lm.stop_token_ids)
    ok = [K.emitted_match(ids, lm.continuation_ids(p, K.emitted_text(v, form)), stop) for p, ids, v in natives if v is not None]
    return sum(ok) / len(ok) if ok else None


def keeper_study(runner, name, u, b, d, read, prompt, arms, **columns):
    """One read of unit u in direction (t_b, t_d) on `prompt`."""
    def gen(_):
        for arm in arms():
            yield replace(arm, candidates=runner.candidates(u, read, arm.prompt) if arm.prompt != prompt else None)
    unit = Unit(f"{u['unit']}|{read}", u["unit"], prompt, runner.candidates(u, read, prompt),
                {k: str(v).lower() for k, v in K.labels(u, read, b, d).items()},
                {"form": "keeper_record", "question": read, **columns})
    return Study(name, lambda: [unit], gen, keeper_reader(runner.lm, u, read), COLUMNS,
                 {"max_new": runner.max_new(read), "batch": runner.batch, "score_chunk": None})


def run_units(runner, units, reads, study, out, info) -> dict:
    """Run every unit's reads (alternating direction) through `study`; returns {unit: direction}."""
    dirs = {u["unit"]: K.direction(i) for i, u in enumerate(units)}
    for u in units:
        runner._memo.clear()
        for read in reads(u):
            run_study(runner.lm, study(u, *dirs[u["unit"]], read), out, info)
    return dirs


def _ci(row: dict | None) -> dict:
    if row is None:
        return dict(EMPTY_CI)
    return {"estimate": row["estimate"], "ci": None if row["lo"] is None else [row["lo"], row["hi"]], "n": row["n_units"]}


# ---- formation: first-unit choice of carrier site and layer ----

CF_SITES = ("c_del", "c_addr")
VARIANT_KEYS = ("R@0", "R@1", "D@0", "D@1", "S01@1", "S10@0", "Pp@0", "Pp@1", "Relay@0", "Relay@1")
YA_KEYS = ("YA@0", "YA@1")
DEPTHS = (1 / 4, 3 / 8, 1 / 2, 5 / 8, 3 / 4)
S1_LB, S2_LB, S3_LB = 0.5, 0.25, 0.25


def _donor_keys(b, d) -> dict:
    return {"R_b": f"R@{b}", "R_d": f"R@{d}", "D_b": f"D@{b}", "D_d": f"D@{d}", "S_d": f"S{b}{d}@{d}",
            "Pp_d": f"Pp@{d}", "Relay": f"Relay@{b}", "Pp_b": f"Pp@{b}"}


def _cf_aligned(lm, u) -> bool:
    spans = lambda r: {k: r["groups"][k] for k in ("OPEN", "H")} | {k: r[k] for k in ("Q", "c", "RG_start", "T")}
    for read in K.READS:
        for site in CF_SITES:
            regs = {k: K.carrier(K.registry(lm, u, k, read), site) for k in VARIANT_KEYS + YA_KEYS}
            base, ya = spans(regs["R@0"]), spans(regs["YA@0"])
            if any(spans(regs[k]) != base for k in VARIANT_KEYS) or spans(regs["YA@1"]) != ya:
                return False
    return True


def _build_split(lm, split, n, seed, constant=False) -> list[dict]:
    colours, seals = K.pools(lm.tokenizer)
    rng, out, rej = random.Random(seed), [], Counter()
    while len(out) < n:
        if sum(rej.values()) > 50 * n + 200:
            raise RuntimeError(f"materials: {split} rejects nearly every unit: {dict(rej)}")
        uid = f"CF-{split}{'c' if constant else ''}-{len(out):04d}"
        u = K.make_unit(rng, lm.tokenizer, uid, colours, seals, constant)
        try:
            ok = _cf_aligned(lm, u)
        except ValueError as e:
            rej[f"registry: {str(e)[:60]}"] += 1
            continue
        if not ok:
            rej["alignment"] += 1
            continue
        out.append(u)
    return out


def materials(cfg, out):
    from src.models import load_model

    if cfg.study.inputs.units:
        (out / "units.json").write_text(dumps(read_json(cfg.study.inputs.units)))
        return
    m = cfg.study.materials
    lm = load_model(cfg.model, weights=False)
    units = {}
    for split in ("dev", "fit", "eval"):
        nv, nc = m.splits[split]
        units[split] = _build_split(lm, split, nv, m.seeds[split])
        if nc:
            units[split] += _build_split(lm, split, nc, m.seeds["eval_const"], constant=True)
    fit = units.pop("fit")
    k = m.inner_dev if len(fit) > 2 * m.inner_dev else max(1, len(fit) // 3)
    inner = {u["unit"] for u in sorted(fit, key=lambda u: seeded_key("CF", "inner-dev", m.seed_key, u["unit"]))[:k]}
    units["inner_dev"] = [u for u in fit if u["unit"] in inner]
    units["fit"] = [u for u in fit if u["unit"] not in inner]
    (out / "units.json").write_text(dumps({"units": units}))


def _cf_edge_blocks(reg, cut, layer, n) -> tuple:
    if cut in ("open", "uncut"):
        return ()
    rows = [("RG", "Q", 0, n), ("RG", "C", 0, layer + 1), ("C", "HQ", 0 if cut == "beta_p" else layer + 1, n)]
    if cut == "X_iso":
        rows.append(("RG", "H", 0, n))
    H = reg["groups"]["H"]
    sets = {"RG": PositionSet(tuple(range(reg["RG_start"], reg["T"])), True), "C": PositionSet((reg["c"],)),
            "HQ": PositionSet(tuple(H + reg["Q"])), "Q": PositionSet(tuple(reg["Q"])), "H": PositionSet(tuple(H))}
    return tuple(EdgeBlock(sets[q], sets[k], lo, hi) for q, k, lo, hi in rows if lo < hi)


def _cf_spec(kind, cut, layer, rec, site, donor=None, wl=None, **kw) -> dict:
    return {"kind": kind, "cut": cut, "layer": layer, "rec": rec, "site": site, "donor": donor, "wl": wl, **kw}


def _first_specs(layers, n) -> list[dict]:
    S = [_cf_spec("native", "uncut", None, r, "c_del") for r in ("R_b", "R_d")]
    S += [_cf_spec("donor", "uncut", None, r, "c_del") for r in ("D_b", "D_d", "S_d", "Pp_d", "Relay")]
    for site, l in product(CF_SITES, layers):
        S += [_cf_spec("native", c, l, r, site) for c, r in product(("X_tab", "beta_p"), ("R_b", "R_d"))]
        S.append(_cf_spec("self", "X_tab", l, "R_b", site, donor="R_b", wl=l))
        for dn in ("Relay", "R_d", "D_b", "D_d", "S_d", "Pp_d"):
            S += [_cf_spec("fs", "X_tab", l, "R_b", site, donor=dn, wl=l),
                  _cf_spec("rand", "X_tab", l, "R_b", site, donor=dn, wl=l, rec_role="R_b")]
        S += [_cf_spec("fs", c, l, "R_b", site, donor=dn, wl=l)
              for c, dns in (("X_iso", ("R_d", "D_b", "D_d")), ("open", ("R_d", "D_d"))) for dn in dns]
        S.append(_cf_spec("fsrg", "X_tab", l, "R_b", site, donor="D_d", wl=max(0, n - 4)))
    return S


def _carrier_state(runner, u, key, site):
    """Block outputs [layer, d] at carrier c of the prompt prefix through c."""
    def get():
        reg = runner.reg(u, key, "badge", site)
        return capture(runner.lm, [reg["input_ids"][:reg["c"] + 1]], [reg["c"]], causal=True)[:, 0, 0]
    return runner.memo(("carrier", u["unit"], key, site), get)


def _cf_write(runner, u, s, keys, read):
    if s["kind"] in ("native", "donor"):
        return None
    rec = runner.reg(u, keys[s["rec"]], read, s["site"])
    if s["kind"] == "fsrg":
        don = runner.reg(u, keys[s["donor"]], read, s["site"])
        P = list(range(don["RG_start"], don["T"]))
        st = capture(runner.lm, [don["input_ids"]], P, layers=[s["wl"]],
                     edges=[_cf_edge_blocks(don, s["cut"], s["layer"], runner.n)], causal=True)[0, 0]
        return Patch(s["wl"], tuple(range(rec["RG_start"], rec["T"])), st, "set")
    src = _carrier_state(runner, u, keys[s["donor"]], s["site"])[s["wl"]]
    if s["kind"] == "rand":
        base = _carrier_state(runner, u, keys[s["rec_role"]], s["site"])[s["wl"]]
        src = dose_random([base[None]], [src[None]], u["unit"], s["site"], read,
                          f"{s['cut']}|{s['donor']}|{s['wl']}|{keys[s['rec_role']]}")[0][0]
    return Patch(s["wl"], (rec["c"],), src[None], "set")


def formation_study(runner, u, b, d, read, specs):
    keys = _donor_keys(b, d)

    def arms():
        for i, s in enumerate(specs[1:], 1):
            reg, patch = runner.reg(u, keys[s["rec"]], read, s["site"]), _cf_write(runner, u, s, keys, read)
            edges = _cf_edge_blocks(reg, s["cut"], s["layer"], runner.n)
            yield Arm(f"formation:{i}", build=lambda r, m, p=patch, e=edges: ([p] if p else [], e), prompt=reg["input_ids"])
    prompt = runner.reg(u, keys[specs[0]["rec"]], read)["input_ids"]
    return keeper_study(runner, "content_formation", u, b, d, read, prompt, arms)


def _capture_forms(runner, units) -> dict:
    texts = defaultdict(list)
    for u in units:
        for read in K.READS:
            for p in (0, 1):
                text = runner.lm.answer_text(runner.native(u, f"R@{p}", read).tokens)
                texts[read].append((text, K.correct_value(u, f"R@{p}", read)))
    return {read: K.capture_form([t for t, _ in texts[read]], read, [v for _, v in texts[read]]) for read in K.READS}


def _validate_forms(runner, rows, units, dirs, forms) -> dict:
    rec_of, out = {"native": "R_b", "formation:1": "R_d"}, {}
    nat = rows[rows["arm"].isin(rec_of) & rows["identity"].notna() & rows["missing"].isna()]
    for read in K.READS:
        sub = []
        for r in nat[nat["question"] == read].to_dict("records"):
            uid = r["subject"]
            val = {v.lower(): v for v in K.inventory(units[uid], read)}.get(r["identity"])
            if val is not None:
                p = runner.reg(units[uid], _donor_keys(*dirs[uid])[rec_of[r["arm"]]], read)["input_ids"]
                sub.append((p, r["tokens"], val, r["text"]))
        share = lambda form: _match_share(runner.lm, [(p, ids, v) for p, ids, v, _ in sub], form)
        f, s0 = dict(forms[read]), share(forms[read])
        if s0 is not None and s0 <= 0.5:
            cands = [dict(zip(("sep", "case", "tail"), p)) for p, _ in f.get("patterns", [])]
            for _, _, v, t in sub:
                lo = t.lower().find(v.lower())
                if lo >= 0 and not t[:lo].strip():
                    got = t[lo:lo + len(v)]
                    cands.append({"sep": t[:lo], "tail": t[lo + len(v):],
                                  "case": "capitalized" if got != v and got == K.cased(v, "capitalized") else "as_listed"})
            best = max(({**f, **c} for c in cands), key=lambda g: share(g) or 0.0, default=None)
            if best is not None and (share(best) or 0.0) > s0:
                f = {**best, "corrected": True}
        s1 = share(f)
        f["valid"], f["match_share"] = s1 is not None and s1 > 0.5, s1
        out[read] = f
    return out


def _cf_selection(rows, specs, layers, *, B, seed) -> dict:
    arm_of = {(s["kind"], s["cut"], s["donor"], s["layer"], s["site"]): f"formation:{i}" for i, s in enumerate(specs[1:], 1)}
    est_specs = [{"name": "pc1", "value": "hit:K'", "by": ["arm"],
                  "arm": {"arm": [arm_of["fs", "X_tab", "Relay", l, s] for s, l in product(CF_SITES, layers)],
                          "question": list(K.K_READS)}}]
    est_specs += [{"name": f"t_fs|{s}|{l}", "statistic": "difference", "value": "hit:r_d",
                   "arm": {"arm": arm_of["fs", "X_tab", "R_d", l, s], "question": list(K.PERIOD_READS)},
                   "against": {"arm": arm_of["rand", "X_tab", "R_d", l, s], "question": list(K.PERIOD_READS)}}
                  for s, l in product(CF_SITES, layers)]
    est, _ = estimate(rows, None, est_specs, B=B, seed=seed)
    pc1_by = {r["by"]["arm"]: _ci(r) for r in est if r["estimand"] == "pc1"}
    tfs_by = {r["estimand"]: _ci(r) for r in est if r["estimand"].startswith("t_fs|")}
    above = lambda e, b: e["ci"] is not None and e["ci"][0] > b
    configs = [{"site": s, "layer": l, "pc1": (pc1 := pc1_by.get(arm_of["fs", "X_tab", "Relay", l, s], dict(EMPTY_CI))),
                "t_fs": tfs_by.get(f"t_fs|{s}|{l}", dict(EMPTY_CI)), "pc1_pass": above(pc1, S1_LB)}
               for s, l in product(CF_SITES, layers)]
    out = {"configs": configs, "rule": {"S1_lower_bound_gt": S1_LB, "S2_lower_bound_gt": S2_LB, "S3_lower_bound_gt": S3_LB}}
    passing = [c for c in configs if c["pc1_pass"]]
    if not passing:
        return {**out, "s1_stop": True, "c_star": None, "l_star": None}
    best = min(passing, key=lambda c: (-(c["t_fs"]["estimate"] if c["t_fs"]["estimate"] is not None else float("-inf")),
                                       c["layer"], CF_SITES.index(c["site"])))
    cs, ls = best["site"], best["layer"]
    s2_pass = above(best["t_fs"], S2_LB)

    def c_fs(cut):
        _, us = estimate(rows, None, [{"name": d, "value": f"hit:{d}",
                                       "arm": {"arm": arm_of["fs", cut, d, ls, cs], "question": list(K.PERIOD_READS)}}
                                      for d in ("D_d", "D_b")], B=1, seed=seed)
        a = {u["unit"]: u["value"] for u in us if u["estimand"] == "D_d"}
        b = {u["unit"]: u["value"] for u in us if u["estimand"] == "D_b"}
        return bootstrap_ci({k: (a[k] + b[k]) / 2 for k in a if k in b}, B=B, seed=seed)
    s3 = {cut: c_fs(cut) for cut in ("X_tab", "X_iso")}
    held = [cut for cut in ("X_tab", "X_iso") if above(s3[cut], S3_LB)]
    f4 = ls - 4 if any(c["pc1_pass"] and c["site"] == cs and c["layer"] == ls - 4 for c in configs) else None
    return {**out, "s1_stop": False, "c_star": cs, "l_star": ls,
            "s2": {"t_fs": best["t_fs"], "pass": s2_pass},
            "s3": {"c_fs": s3, "f2_cut": held[0] if held else None, "held": held}, "f4_layer": f4}


def formation(runner, e, out, info):
    units = read_json(e.inputs.units or out / "units.json")["units"]["dev"][:e.limit]
    runner.forms = _capture_forms(runner, units)
    layers = e.layers or sorted({round(runner.n * f) for f in DEPTHS})
    specs = _first_specs(layers, runner.n)
    dirs = run_units(runner, units, lambda u: K.READS, lambda *a: formation_study(runner, *a, specs), out, info)
    rows = table.read(out / "rows.jsonl", "rows", COLUMNS)
    (out / "forms.json").write_text(dumps(_validate_forms(runner, rows, {u["unit"]: u for u in units}, dirs, runner.forms)))
    (out / "selection.json").write_text(dumps(_cf_selection(rows, specs, layers, B=e.B, seed=e.seed)))


# ---- routing: position-group clamps and routes ----

STEP1_SINGLE = (8, 14, 20, 26)
STEP1_STARTS = (2, 6, 10, 14, 18, 22, 26, 30)
STEP2_LAYERS = (4, 8, 12, 16, 20, 24, 28)
STEP1_READS = ("badge", "colour", "seal")
STEP2_READS = ("badge", "colour", "seal", "name")
ALL = 0
TIME_SINGLE_GROUPS = ("Y", "Z", "A", "c_addr", "c_del", "read_stem", "read_rest", "read_tail", "X+read_stem")
CONTENT_SINGLE_GROUPS = ("H_a", "H_rest", "Y", "Z", "A", "c_del", "read_stem", "read_remainder")
RELAY_GROUPS = ("c_addr", "A", "c_del", "A+c_del")
TIME_CLAMP_GROUPS = ("c_addr", "c_del", "A+c_del", "X", "read_stem", "X+read_stem")
CELLS = ("A+c_del", "c_del", "read_stem")
STEP1_NATIVES = ("records_b", "records_d", "period_swap_b", "address_swap_b", "other_period_swap_b", "redrawn_b", "line_exchange_d", "relay_b")
STEP2_NATIVES = STEP1_NATIVES + ("address_swap_d",)
TIME_ROUTES = {"Y->read_remainder": ("records_d", "X+read_stem", "records_b"), "Y->read_stem+read_remainder": ("records_d", "X", "records_b"),
               "Y->X": ("records_b", "X", "records_d"), "Y->X+read_stem": ("records_b", "X+read_stem", "records_d")}
CONTENT_ROUTES = {"H->read_remainder": ("donor", "Y+X+read_stem", "records_b"), "H->read_stem+read_remainder": ("donor", "Y+X", "records_b"),
                  "H->X": ("records_b", "X", "2pass"), "H->X+read_stem": ("records_b", "X+read_stem", "2pass")}
CONTENT_DONORS = ("period_swap_b", "address_swap_b")
STEP2_SINGLE_ARMS = (("period_swap", "period_swap_b", "state"), ("other_period_swap", "other_period_swap_b", "state"), ("period_swap_random", "period_swap_b", "random"), ("address_swap", "address_swap_b", "state"),
                     ("redrawn", "redrawn_b", "state"), ("line_exchange", "line_exchange_d", "state"))
STEP2_CLAMP_ARMS = (("period_swap", "period_swap_b", "state"), ("other_period_swap", "other_period_swap_b", "state"), ("address_swap", "address_swap_b", "state"))
STEP2_ALL_LAYER_ARMS = (("period_swap_random", "period_swap_b", "random"), ("redrawn", "redrawn_b", "state"), ("line_exchange", "line_exchange_d", "state"))
PCS = (("positive_control_year", "records_d", "Y", 1), ("positive_control_address", "relay_b", "A", 1), ("positive_control_period_swap_history", "period_swap_b", "H_delta", 2), ("positive_control_address_swap_history", "address_swap_b", "H_delta", 2))
UNIONS = {"X": ("Z", "A", "c_del"), "A+c_del": ("A", "c_del"), "X+read_stem": ("Z", "A", "c_del", "read_stem"), "read_remainder": ("read_rest", "read_tail"),
          "read_stem+read_remainder": ("read_stem", "read_rest", "read_tail"), "Y+X": ("Y", "Z", "A", "c_del"), "Y+X+read_stem": ("Y", "Z", "A", "c_del", "read_stem"),
          "Y+X+read_stem+read_remainder": ("Y", "Z", "A", "c_del", "read_stem", "read_rest", "read_tail")}
DONOR_GROUPS = ("H_a", "H_rest", "H_delta")
CRITERION_ROW = "step1|route|Y->X+read_stem"
RECORDED_ROW_PARTS = {"step2": "S2", "period_swap_random": "O1r", "read_stem": "RQ0"}
HEADLINE_GROUPS = ("c_del", "A+c_del", "read_stem")


def _at_depth(n_layers, layers) -> tuple[int, ...]:
    return tuple(min(n_layers - 1, round(l * n_layers / 32)) for l in layers)


def _cr_spec(step, row, op, rec, donor=None, grp=None, layer=None, start=None, kind="state", route=None, src=None, arm=None) -> dict:
    return {"step": step, "row": row, "op": op, "rec": rec, "donor": donor, "group": grp, "layer": layer, "start": start,
            "kind": kind, "route": route, "src": src, "arm": arm or (row.split("|") + [row])[1]}


def _start_name(s) -> str:
    return "all" if s == ALL else f"from{s}"


def _route_specs(step) -> list[dict]:
    return [_cr_spec(step, f"step{step}|route|{name}", "route", rec, donor=src, grp=g, route=name, src=src, arm="route")
            for name, (rec, g, src) in TIME_ROUTES.items()] + [
        _cr_spec(step, f"step{step}|route|{name}|{dn}", "route", dn if rec == "donor" else rec, donor=dn, grp=g,
                 route=name, src=("2pass", dn) if src == "2pass" else src, arm="route")
        for dn, (name, (rec, g, src)) in product(CONTENT_DONORS, CONTENT_ROUTES.items())]


def _grid_specs(step, op, rows_spec):
    out = []
    for arm, dn, kind, groups, vals in rows_spec:
        for g, v in product(groups, vals):
            kw = {"layer": v} if op == "single" else {"start": v}
            tag = f"L{v}" if op == "single" else _start_name(v)
            out.append(_cr_spec(step, f"step{step}|{arm}|{g}|{tag}", op, "records_b", dn, g, kind=kind, arm=arm, **kw))
    return out


def _step1_specs(n_layers=32) -> list[dict]:
    L, S = _at_depth(n_layers, STEP1_SINGLE), _at_depth(n_layers, STEP1_STARTS)
    singles = [("time", "records_d", "state", TIME_SINGLE_GROUPS, L),
               ("period_swap", "period_swap_b", "state", CONTENT_SINGLE_GROUPS, L),
               ("address_swap", "address_swap_b", "state", CONTENT_SINGLE_GROUPS, L),
               ("relay", "relay_b", "state", RELAY_GROUPS, L)]
    return ([_cr_spec(1, f"step1|native|{r}", "native", r, arm="native") for r in STEP1_NATIVES]
            + _grid_specs(1, "single", singles)
            + _grid_specs(1, "clamp", [("time-clamp", "records_d", "state", TIME_CLAMP_GROUPS, (ALL,) + S)])
            + _route_specs(1))


def _step2_specs(n_layers=32) -> list[dict]:
    L = _at_depth(n_layers, STEP2_LAYERS)
    singles = [(*x, CELLS, L) for x in STEP2_SINGLE_ARMS] + [("address_swap_donor_year", "address_swap_d", "state", ("A+c_del",), L)]
    clamps = ([(*x, CELLS, (ALL,) + L) for x in STEP2_CLAMP_ARMS] + [(*x, CELLS, (ALL,)) for x in STEP2_ALL_LAYER_ARMS]
              + [("address_swap_donor_year", "address_swap_d", "state", ("A+c_del",), (ALL,) + L)])
    return ([_cr_spec(2, f"step2|native|{r}", "native", r, arm="native") for r in STEP2_NATIVES]
            + _grid_specs(2, "single", singles) + _grid_specs(2, "clamp", clamps) + _route_specs(2)
            + [_cr_spec(2, f"step2|{nm}|{g}|L{l}", "single", "records_b", dn, g, layer=l, arm=nm) for nm, dn, g, l in PCS])


def _roles(b, d) -> dict:
    return {"records_b": f"R@{b}", "records_d": f"R@{d}", "period_swap_b": f"Dpp@{b}", "address_swap_b": f"Dp@{b}",
            "address_swap_d": f"Dp@{d}", "other_period_swap_b": f"Do@{b}", "redrawn_b": f"D@{b}",
            "line_exchange_d": f"S{b}{d}@{d}", "relay_b": f"Relay@{b}"}


def _group(reg, name, rec_ids=None) -> list[int]:
    g = reg["groups"]
    if name in g:
        return list(g[name])
    if name in UNIONS:
        return sorted(p for k in UNIONS[name] for p in g[k])
    if name in DONOR_GROUPS:
        H = g["H"]
        diff = [i for i in H if reg["input_ids"][i] != rec_ids[i]]
        if not diff:
            return []
        if name == "H_a":
            return diff
        later = [i for i in H if i >= diff[0]]
        return later if name == "H_delta" else [i for i in later if i not in set(diff)]
    raise KeyError(name)


def _unit_states(runner, R, specs) -> dict:
    """Block outputs of every role the specs read, and the two-pass states of the content routes' donors (the donor
    prompt with its year span clamped to the records' states)."""
    roles, twopass = set(), set()
    for s in specs:
        if s["op"] == "native":
            continue
        roles.add(s["rec"])
        if s["op"] == "route" and isinstance(s["src"], str):
            roles.add(s["src"])
        elif s["op"] == "route":
            twopass.add(s["src"][1])
        else:
            roles.add(s["donor"])
    if twopass:
        roles.add("records_b")
    st = {r: runner.states(R(r)["input_ids"]) for r in sorted(roles)}
    for dn in sorted(twopass):
        Y = _group(R(dn), "Y")
        st[("2pass", dn)] = runner.states(R(dn)["input_ids"], clamp=(Y, st["records_b"][:, Y]))
    return st


def _writes(runner, u, read, sp, R, st):
    """(positions, [(layer, values)]) of one routing spec."""
    if sp["op"] == "native":
        return [], []
    P = _group(R(sp["donor"]) if sp["group"] in DONOR_GROUPS else R(sp["rec"]), sp["group"], rec_ids=R("records_b")["input_ids"])
    if not P:
        return [], []
    layers = ([sp["layer"]] if sp["op"] == "single" else list(range(sp["start"], runner.n)) if sp["op"] == "clamp"
              else list(range(runner.n)))
    if sp["op"] == "route":
        src = st[sp["src"] if isinstance(sp["src"], str) else tuple(sp["src"])]
        vals = [src[l, P] for l in layers]
    elif sp["kind"] == "random":
        base = [st[sp["rec"]][l, P] for l in layers]
        don = [st[sp["donor"]][l, P] for l in layers]
        rid = "|".join(RECORDED_ROW_PARTS.get(part, part) for part in sp["row"].split("|"))
        vals = dose_random(base, don, u["unit"], RECORDED_ROW_PARTS.get(sp["group"], sp["group"]), read, f"{rid}|104")
    else:
        vals = [st[sp["donor"]][l, P] for l in layers]
    return P, list(zip(layers, vals))


def arm_name(spec):
    part = spec["row"].split("|")[1:]
    if part[0] == "native":
        return "native" if part[1] == "records_b" else "native:" + part[1]
    return "|".join(part)


def routing_study(runner, u, b, d, read, specs):
    ro = _roles(b, d)
    R = lambda role: runner.reg(u, ro[role], read)

    def arms():
        st = _unit_states(runner, R, specs)
        for spec in specs:
            name = arm_name(spec)
            if name == "native":
                continue
            source = spec["row"].split("|")[1]
            if spec["op"] == "native":
                arm = replace(NATIVE, name=name, role="reference", columns={"source": source})
            else:
                pos, writes = _writes(runner, u, read, spec, R, st)
                arm = set_state(name, dict(writes), pos, source=source, cell=name.split("|", 1)[1])
            yield replace(arm, prompt=R(spec["rec"])["input_ids"])
    return keeper_study(runner, "content_routing", u, b, d, read, R("records_b")["input_ids"], arms,
                        varying=not u["constant"])


def _capture_read(runner, units, read):
    """The emitted form of one read under its forced prefix, extended by the modal non-alphanumeric lead of the native
    answers."""
    def natives(prefix):
        runner.forms[read] = {**runner.forms[read], "prefix": prefix, "sep": " ", "case": "as_listed", "tail": "."}
        out = []
        for u in units:
            for p in (0, 1):
                r = runner.native(u, f"R@{p}", read, scored=True)
                text = runner.lm.answer_text(r.tokens)
                out.append((runner.reg(u, f"R@{p}", read)["input_ids"], r.tokens, text,
                            _parse_read(text, u, read, r.done)[0], K.correct_value(u, f"R@{p}", read)))
        return out
    old = runner.forms[read].get("prefix") or K.PREFIX[read]
    leads = Counter()
    for *_, text, _, v in natives(old):
        lo = text.lower().find(v.lower())
        if lo >= 0:
            leads[text[:lo]] += 1
    add = (leads.most_common(1)[0][0] if leads else " ").strip()
    new = old + add if add and all(not ch.isalnum() for ch in add) else old
    second = natives(new)
    runner.forms[read] = {**K.capture_form([x[2] for x in second], read, [x[4] for x in second], prefix=new), "prefix": new}
    share = _match_share(runner.lm, [(p, ids, v) for p, ids, _, v, _ in second], runner.forms[read])
    runner.forms[read].update(valid=share is not None and share > 0.5, match_share=share, recaptured=True)


def _clamp_estimates(target: Path, period_reads, B: int, seed: int = 20261023):
    """(reads, arm -> margin change r_d - r_b vs native over step-1 rows)."""
    reads = [r for r in STEP1_READS if r in period_reads]
    rows, scores = table.read(target / "rows.jsonl", "rows", COLUMNS), table.read(target / "scores.jsonl", "scores")
    est, _ = estimate(rows, scores, [{"name": "clamp", "statistic": "difference", "value": {"margin": ["r_d", "r_b"]},
                                      "arm": {"source": ["time-clamp", "route"], "question": reads}, "against": "native",
                                      "by": ["arm"]}], B=B, seed=seed)
    by = {r["by"]["arm"]: _ci(r) for r in est}
    return reads, lambda rid: by.get(rid.split("|", 1)[1], dict(EMPTY_CI))


def _route_rule(reads, est, n_layers=32) -> dict:
    starts = _at_depth(n_layers, STEP1_STARTS)
    clamp_id = lambda g, s: f"step1|time-clamp|{g}|{_start_name(s)}"

    def half_rule(g):
        full, per = est(clamp_id(g, ALL)), {s: est(clamp_id(g, s)) for s in starts}
        ok = [s for s in starts if full["estimate"] is not None and full["estimate"] > 0 and per[s]["estimate"] is not None
              and per[s]["estimate"] >= 0.5 * full["estimate"]]
        return (max(ok) if ok else None), full, per

    allg = {g: est(clamp_id(g, ALL)) for g in HEADLINE_GROUPS}
    lb = lambda g: allg[g]["ci"][0] if allg[g]["ci"] else float("-inf")
    g_star = max(HEADLINE_GROUPS, key=lambda g: (lb(g), -HEADLINE_GROUPS.index(g)))
    l_star, _, per = half_rule(g_star)
    span = g_star if g_star in ("A+c_del", "read_stem") else "A+c_del"
    lb_star, span_full, span_per = half_rule(span)
    return {"reads": reads, "all_layer": allg, "headline_group": g_star, "headline_layer": l_star,
            "from_l": {str(s): v for s, v in per.items()}, "bdas_span": span,
            "bdas_layer": starts[0] if lb_star is None else lb_star,
            "bdas_span_all_layer": span_full, "bdas_span_from_l": {str(s): v for s, v in span_per.items()}}


def _route_criterion(reads, est, rule) -> dict:
    alt_id = f"step1|time-clamp|{rule['bdas_span']}|{_start_name(rule['bdas_layer'])}"
    prim, alt = est(CRITERION_ROW), est(alt_id)
    pos = lambda e: e["ci"] is not None and e["ci"][0] > 0
    return {"reads": reads, "primary": {"row": CRITERION_ROW, **prim, "lower_bound_positive": pos(prim)},
            "alternative": {"row": alt_id, **alt, "lower_bound_positive": pos(alt)}, "bdas": pos(prim) or pos(alt)}


def routing(runner, e, out, info):
    material = read_json(e.inputs.units)["units"]
    for read in e.recapture:
        _capture_read(runner, material["dev"][:e.limit], read)
    (out / "forms.json").write_text(dumps(runner.forms))
    valid = {r for r in K.PERIOD_READS if runner.forms.get(r, {}).get("valid")}
    for step, units, reads, specs, target in (
        (1, material["fit"][:e.route_units], STEP1_READS, _step1_specs(runner.n), out / "screen"),
        (2, material["eval"], STEP2_READS, _step2_specs(runner.n), out),
    ):
        units = units[:e.limit]
        specs = list({s["row"]: s for s in specs if s["layer"] is None or s["layer"] < runner.n}.values())
        if e.arm_rows:   # the first rows of every arm family
            specs = [s for i, s in enumerate(specs) if sum(x["arm"] == s["arm"] for x in specs[:i]) < e.arm_rows]
        wanted = [r for r in reads if r in valid or (step == 2 and r in K.K_READS)]
        run_units(runner, units, lambda u: wanted, lambda *a: routing_study(runner, *a, specs), target, info)
        if step == 1:
            reads_, est = _clamp_estimates(target, valid, e.B)
            rule = _route_rule(reads_, est, runner.n)
            (out / "route-rule.json").write_text(dumps(rule))
            (out / "route-criterion.json").write_text(dumps(_route_criterion(reads_, est, rule)))


# ---- study stages ----

def run(cfg, out: Path):
    from src.models import load_model

    e = cfg.study
    forms = read_json(e.inputs.cf_forms) if e.design == "routing" else {}
    runner = Keeper(load_model(cfg.model), forms, e.max_new, e.batch)
    {"formation": formation, "routing": routing}[e.design](runner, e, out, run_info(cfg))


STAGES = {"materials": materials, "run": run}
