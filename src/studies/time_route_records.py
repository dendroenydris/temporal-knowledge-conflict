"""time_route in fictional leader-history contexts: stem_dependence, record_views and site_candidates."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig

from src.core import table
from src.core.outcomes import outcome
from src.core.stats import where
from src.scenarios import leader_histories as LH
from src.scenarios import leader_history_views as LV
from src.interventions import EdgeBlock, PositionSet, capture
from src.study.arms import NATIVE, compose, cut, set_state
from src.studies import leader_answers as AT
from src.study.runner import Study, Unit, run_info, run_study
from src.study.screen import Screen, screen_confirm
from src.utils.formats import dumps, read_json
from src.utils.hashing import seeded_order

COLUMNS = {"family": str}
SCORE_ROLES = ("A", "B", "C", "filler", "FA", "FB", "FC")
PERSONS = ("A", "B", "C", "FA", "FB", "FC", "filler")
RECORDED_TIME_SITE_HASH_KEY = "lC"


def _unit_names(u, filler: str | None) -> dict[str, str]:
    return {**LH.inventory(u), **({"filler": filler} if filler else {})}


def _swap_ab(c: str) -> str:
    return {"A": "B", "B": "A"}.get(c, c)


def _stem_states(lm, sources: dict, W, *, attentions: bool) -> tuple[dict, list | None]:
    names = list(sources)
    T = len(sources[names[0]])
    got = [] if attentions else None
    H = capture(lm, [sources[k] for k in names], list(W) + [T - 1], attentions=got)
    at_W = H[:, :, :len(W)]
    states = {k: at_W[:, i] for i, k in enumerate(names)}
    if got is None:
        return states, None
    att = torch.stack([a[0].float() for a in got])
    return states, att[:, :, list(W), :].mean(dim=(0, 1, 2)).cpu().tolist()


def _rule_name_site_layer(curve: dict) -> tuple[int, str]:
    ok = [l for l, v in curve.items() if v is not None and v >= 0.8]
    if ok:
        return max(ok), "largest layer with N-hit >= 0.8"
    best = max(v for v in curve.values() if v is not None)
    return max(l for l, v in curve.items() if v == best), "no layer reaches 0.8: latest layer with the maximum hit"


def _argmax_early(curve: dict) -> int:
    best = max(v for v in curve.values() if v is not None)
    return min(l for l, v in curve.items() if v == best)


class _LeaderUnits:
    def __init__(self, lm, materials: dict):
        self.lm, self.materials = lm, materials
        self.units = {u["unit_id"]: u for u in materials["units"]}
        self._prompts, self._states = {}, {}

    def pool(self, name: str, limit=None) -> list[dict]:
        units = [u for u in self.materials["units"] if u["pool"] == name]
        return units[:limit] if limit else units

    def prompt(self, uid: str, key) -> dict:
        u = self.units[uid]
        if uid not in self._prompts:
            self._prompts[uid] = LH.verified_prompts(self.lm, u)
        return self._prompts[uid][key]

    def states(self, uid: str, key, site: str, layers) -> dict:
        if (uid, key) not in self._states:
            p = self.prompt(uid, key)
            at = sorted(set(p["H_A"]) | set(p["W"]) | set(p["R"]))
            self._states = {(uid, key): (at, capture(self.lm, [p["input_ids"]], at)[:, 0])}
        at, values = self._states[(uid, key)]
        ix = [at.index(q) for q in self.prompt(uid, key)[site]]
        return {l: values[l][ix] for l in layers}


@where
def dated(rows):
    """Rows of a question that states a time."""
    return rows["time"].notna()


@outcome
def drho(rows, scores):
    """D^rho of an evaluation unit, arm and view (on its decade-0 row)."""
    by = table.score_bank(scores, "full")
    out = pd.Series(np.nan, index=rows.index)
    d = rows[rows["time"].notna()]
    for _, g in d.groupby(["model", "form", "subject", "family", "arm"], dropna=False, sort=False):
        if sorted(g["time"]) != list(LH.DECADES):
            continue
        row = dict(zip(g["time"].astype(int), g["row"]))
        gold = dict(zip(g["time"].astype(int), g["labels"].map(lambda x: x["gold"])))
        m = lambda k, c: by.get(row[k], {}).get(c, np.nan) - by.get(row[k], {}).get("C" if c != "C" else "B", np.nan)
        out[g.index[g["time"] == 0][0]] = np.mean([np.mean([m(k, c) for k in row if gold[k] == c])
                                                   - np.mean([m(k, c) for k in row if gold[k] != c]) for c in "ABC"])
    return out


@outcome
def hit_off_modal(rows, scores):
    """hit:gold at the decades whose holder is not the view's modal native answer (column `modal`)."""
    gold = rows["labels"].map(lambda x: (x or {}).get("gold"))
    v = (rows["identity"] == gold).astype(float)
    return v.where(rows["missing"].isna() & gold.notna() & (gold != rows["modal"]), np.nan)


@outcome
def truncated(rows, scores):
    """The generation reached its cap without a readable answer."""
    return ((rows["done"] == False) & (rows["relation"] == "empty")).astype(float)  # noqa: E712


def view_modal(rows: pd.DataFrame) -> pd.DataFrame:
    """Rows with `modal`: the most frequent native answer of the unit's view over the four decades."""
    n = rows[(rows["arm"] == "native") & rows["time"].notna()]
    keys = ["model", "form", "subject", "family"]

    def mode(x):
        values = x.mode()
        return values.iloc[0] if len(values) else None
    modal = n.groupby(keys, dropna=False)["relation"].agg(mode)
    return rows.assign(modal=[modal.get(k) for k in rows[keys].itertuples(index=False, name=None)])


ARMS = {"stem:tp": ("stem", "tp", "rec"), "stem:cp": ("stem", "cp", "rec"), "stem:fsame": ("stem", "fsame", "rec"),
        **{f"stem:{v}": ("stem", v, "rec") for v in ("vacA", "vacB", "vacC", "allvac")},
        "stem:op": ("stem", "op", "rec"), "stem:aswap": ("stem", "aswap", "rec"), "stem:bswap": ("stem", "bswap", "rec"),
        "cut:W-H": ("cut", "H_all", "rec"), **{f"cut:W-H{c}": ("cut", f"line:{c}", "rec") for c in "ABC"},
        **{f"ctl-{m}:W-H": ("cut", f"hdr:{m}:H_all", "rec") for m in ("count", "mass")},
        **{f"ctl-{m}:W-H{c}": ("cut", f"hdr:{m}:line:{c}", "rec") for c in "ABC" for m in ("count", "mass")},
        "cut:POST-H": ("post", "H_all", "rec_dated"), "pc:POST-H+literal": ("literal", "H_all", "rec_dated"),
        **{f"{f}:stem:rec": ("stem", "rec", f) for f in LV.PERMUTED_KINDS}}


def arms_for(family: str, dated_: bool, filler: bool, stem_only: bool, literal: bool) -> list[str]:
    out = []
    for arm, (kind, src, fam) in ARMS.items():
        if fam.split("_")[0] != family or (fam == "rec_dated" and not dated_) or (stem_only and kind != "stem") \
                or (src.startswith("vac") or src == "allvac") and not filler or (kind == "literal" and not literal):
            continue
        out.append(arm)
    return out


def header_controls(sets: dict, mass, unit_id: str) -> dict:
    out, header = {}, sets["header"]
    for t in ("H_all", "line:A", "line:B", "line:C"):
        n = len(sets[t])
        out[f"hdr:count:{t}"] = sorted(header if n >= len(header) else seeded_order(header, unit_id, t)[:n])
        target, total, pick = sum(mass[j] for j in sets[t]), 0.0, []
        for i in sorted(header, key=lambda j: (-mass[j], j)):
            if abs(total + mass[i] - target) < abs(total - target):
                pick.append(i)
                total += mass[i]
        out[f"hdr:mass:{t}"] = sorted(pick)
    return out


def stem_units(lm, e, u, donor: dict, templates: dict, stem_only: bool) -> list[Unit]:
    filler, rec = donor["filler"], u["recipient"]
    prompts = LH.verified_prompts(lm, u)
    donors = LV.stem_donor_prompts(lm, u, filler, prompts)
    if LH.ids_digest(donors) != donor["ids_sha256"]:
        raise ValueError(f"{u['unit_id']}: stem-donor token ids differ from the donor table")
    literals = None if stem_only or donor["literal_ids_sha256"] is None else LV.literal_stems(lm, u, prompts)
    spans, W = LH.line_spans(lm, rec, u["years"][0]), prompts[("rec", 0)]["W"]
    sets = {"W": list(W), "H_all": list(spans["H_all"]), "header": list(spans["header"]),
            **{f"line:{c}": sorted(i for k, line in enumerate(spans["lines"]) if rec["pattern"][k] == c for i in line)
               for c in "ABC"}}
    sources = {"rec": prompts[("rec", 0)], **{k: donors[(k, 0)] for k in LV.STEM_KINDS if (k, 0) in donors},
               "aswap": prompts[("aswap", 0)], "bswap": prompts[("bswap", 0)],
               **{f"lit{k}": x for k, x in enumerate(literals or [])}}
    states, mass = _stem_states(lm, {k: p["input_ids"] for k, p in sources.items()}, W, attentions=not stem_only)
    if mass is not None:
        sets.update(header_controls(sets, mass, u["unit_id"]))
    names, rp = _unit_names(u, filler), rec["pattern"]
    pattern = {"rec": rp, "tp": "".join(_swap_ab(c) for c in rp), "cp": LV.cp_pattern(rp), "op": rp}
    cells = {c["decade"]: c for c in LV.op_labels(rp) if c["usable_k"] and c["usable_S"]}
    calls = [("rec", k, prompts[("rec", k)]) for k in (*LH.DECADES, LH.UNDATED)]
    calls += [(f, k, donors[(f, k)]) for f in LV.PERMUTED_KINDS for k in LH.DECADES]
    out = []
    for fam, k, p in calls:
        if p["W"] != W:
            raise ValueError(f"{u['unit_id']}: {fam}|{k} stem positions differ")
        roles = [r for r in SCORE_ROLES if r in names]
        conts = AT.continuations(lm, p["input_ids"], templates, {r: names[r] for r in roles}, rec["org"], p["year"])
        labels = {r: r for r in roles}
        if k != LH.UNDATED:
            labels["gold"] = pattern[fam][k]
            if fam == "rec" and k in cells:
                labels.update(lk=cells[k]["lk"], lS=cells[k]["lS"])
        out.append(Unit(f"{u['unit_id']}|{fam}|{k}", u["unit_id"], list(p["input_ids"]), conts, labels,
                        {"form": "leader_record", "family": fam, "time": None if k == LH.UNDATED else k},
                        {"states": states, "sets": sets, "W": W, "decade": k, "literal": literals is not None,
                         "filler": filler is not None, "names": names, "org": rec["org"]}))
    return out


def stem_arms(lm, x: Unit, stem_only: bool) -> list:
    d, L = x.data, len(lm.layers)
    W, fam, k = d["W"], x.columns["family"], d["decade"]
    after = PositionSet(tuple(range(max(W) + 1, len(x.prompt))), generated=True)
    out = []
    for arm in arms_for(fam, k != LH.UNDATED, d["filler"], stem_only, d["literal"]):
        kind, src, _ = ARMS[arm]
        name = arm.split(":", 1)[1] if fam != "rec" else arm
        if kind in ("stem", "literal"):
            a = set_state(name, {l: d["states"][f"lit{k}" if kind == "literal" else src][l] for l in range(L)}, W, source=src)
            if kind == "literal":
                a = compose(name, cut(name, (EdgeBlock(after, PositionSet(tuple(d["sets"]["H_all"])), 0, L),)), a)
        elif kind == "cut":
            a = cut(name, (EdgeBlock(PositionSet(tuple(W)), PositionSet(tuple(d["sets"][src])), 0, L),))
        else:
            a = cut(name, (EdgeBlock(after, PositionSet(tuple(d["sets"]["H_all"])), 0, L),))
        out.append(a)
    return out


def reader(lm):
    def read(u, tokens, done):
        r = AT.read_answer(lm, tokens, done, u.data["names"])
        if r["mode_violation"]:
            return {"done": done, "missing": "mode_violation"}
        i, _ = AT.lenient_answer(r["text"], u.data["names"], u.data["org"], truncated=not done)
        return {"text": r["text"], "done": done, "identity": i if i in PERSONS else None, "relation": i,
                "answer_form": "singleton" if i in PERSONS else "empty" if i == "empty" else "several"}
    return read


BATTERY = ("tp", "cp", "op", "allvac", "vacA", "vacB", "vacC", "aswap", "bswap")
VIEW_ARMS = {"rec:stem:tm": ("stem", "tm", "rec", None), "rec:stem:ir": ("stem", "ir", "rec", None),
             **{f"kv:stem:{s}": ("stem", s, "rec", "tm") for s in ("rec", "aswap", "bswap", "op", "tp")},
             "kvf:stem:rec": ("stem", "rec", "rec", "tf"), "tm:stem:rec": ("stem", "rec", "tm", None),
             **{f"tm:stem:{d}": ("stem", d, "tm", None) for d in BATTERY}, "tf:stem:rec": ("stem", "rec", "tf", None),
             "av:stem:rec": ("stem", "rec", "av", None), "rec:stem:ir-wm": ("matched", "ir2", "rec", None),
             "rec:stem:irx-wm": ("matched", "irx", "rec", None)}
LAMBDA_MAX = {"ir2": None, "irx": 1.0}
STATE_ARMS = ("tm:stem:rec", "tf:stem:rec", "rec:stem:tm", "rec:stem:irx-wm", "av:stem:rec")


def view_units(lm, e, u, donor: dict, view: dict, templates: dict, state_only: bool) -> list[Unit]:
    uid, rec, filler = u["unit_id"], u["recipient"], donor["filler"]
    prompts = LH.verified_prompts(lm, u)
    donors_ = LV.stem_donor_prompts(lm, u, filler, prompts)
    views = LV.view_prompts(lm, u, view["shift"], view["tenure_filler"], filler, prompts)
    if LH.ids_digest(donors_) != donor["ids_sha256"] or LH.ids_digest(views) != view["ids_sha256"]:
        raise ValueError(f"{uid}: stem-donor or record-view token ids differ from their tables")
    literals = None if view["literal_ids_sha256"] is None else \
        LV.literal_stems(lm, u, hist=LV.tenure_view(rec, shift=view["shift"]))
    spans, W = LH.line_spans(lm, rec, u["years"][0]), prompts[("rec", 0)]["W"]
    have = {"tf": view["tenure_filler"] is not None, "vac": filler is not None, "lit": literals is not None}
    prompt = {("rec", k): prompts[("rec", k)] for k in LH.DECADES}
    prompt.update({key: p for key, p in views.items() if key[0] != "ir"})
    prompt.update({("tmlit", k): x for k, x in enumerate(literals or [])})
    src = {"rec": prompts[("rec", 0)], "tm": views[("tm", 0)], "ir": views[("ir", 0)], "aswap": prompts[("aswap", 0)],
           "bswap": prompts[("bswap", 0)], **({"tf": views[("tf", 0)]} if have["tf"] else {}),
           **{k: donors_[(k, 0)] for k in BATTERY if (k, 0) in donors_},
           "ir2": LV.in_range_prompt(lm, u, prompts), "irx": LV.line_shift_prompt(lm, u, prompts, LV.in_range_line_shifts(u))}
    raw, _ = _stem_states(lm, {k: p["input_ids"] for k, p in src.items()}, W, attentions=False)
    L = len(lm.layers)
    states = {s: [raw[s][l] for l in range(L)] for s in raw}
    for s, cap in LAMBDA_MAX.items():
        gap = lambda a, l: float((raw[a][l] - raw["rec"][l]).norm())
        lam = [min(cap or np.inf, gap("tm", l) / gap(s, l)) if gap(s, l) > 0 else 0.0 for l in range(L)]
        states[f"{s}-wm"] = [raw["rec"][l] + lam[l] * (raw[s][l] - raw["rec"][l]) for l in range(L)]
    names = _unit_names(u, filler)
    roles = [r for r in SCORE_ROLES if r in names]
    cells = {c["decade"]: c for c in LV.op_labels(rec["pattern"]) if c["usable_k"] and c["usable_S"]}
    out = []
    for (v, k), p in sorted(prompt.items(), key=lambda x: (x[0][0], x[0][1])):
        if (v == "tf" and not have["tf"]) or (v == "av" and not have["vac"]):
            continue
        reg = prompts[("rec", k)]
        conts = AT.continuations(lm, p["input_ids"], templates, {r: names[r] for r in roles}, rec["org"], reg["year"])
        labels = {**{r: r for r in roles}, "gold": rec["pattern"][k],
                  **({"lk": cells[k]["lk"], "lS": cells[k]["lS"]} if k in cells else {})}
        arms = [a for a, (_, s, pv, kv) in VIEW_ARMS.items() if pv == v and (not state_only or a in STATE_ARMS)
                and (s in states or f"{s}-wm" in states) and (kv != "tf" or have["tf"])
                and (s not in ("allvac", "vacA", "vacB", "vacC") or have["vac"])]
        keys = {kv: prompt[(kv, k)]["input_ids"] for kv in ("tm", "tf") if (kv, k) in prompt}
        out.append(Unit(f"{uid}|{v}|{k}", uid, list(p["input_ids"]), conts, labels,
                        {"form": "leader_record", "family": v, "time": k},
                        {"arms": arms, "states": states, "W": W, "H": spans["H_all"], "keys": keys, "names": names,
                         "org": rec["org"]}))
    return out


def view_arms(x: Unit) -> list:
    d, out = x.data, []
    for arm in d["arms"]:
        kind, s, view, kv = VIEW_ARMS[arm]
        st = d["states"][f"{s}-wm" if kind == "matched" else s]
        a = set_state(arm.split(":", 1)[1] if arm.startswith(f"{view}:") else arm, dict(enumerate(st)), d["W"], source=s)
        if kind == "matched":
            out.append(replace(NATIVE, name=a.name.replace("stem:", "native:", 1), role="reference"))
        out.append(a if kv is None else replace(a, prefix_kv=(d["keys"][kv], list(d["H"]), "k")))
    return out


def _inputs(e):
    up = Path(e.inputs.leader_records)
    materials = LH.load(e.inputs.materials or up / "materials.json")
    return materials, read_json(e.inputs.templates or up / "frames.json")["frames"]


def donors(cfg: DictConfig, out: Path) -> None:
    from src.models import load_model
    e = cfg.study
    materials, _ = _inputs(e)
    lm, pools = load_model(cfg.model, weights=False), tuple(e.donor_pools)
    d = LV.build_stem_donors(lm, materials, pools)
    (out / "donors.json").write_text(dumps(d))
    if e.variant == "record_views":
        (out / "record-views.json").write_text(dumps(LV.build_record_views(lm, materials, d, pools)))


def run(cfg: DictConfig, out: Path) -> None:
    from src.models import load_model
    e = cfg.study
    materials, templates = _inputs(e)
    donor = read_json(e.inputs.donors or out / "donors.json")["units"]
    lm = load_model(cfg.model)
    stem_only, info = not lm.supports_edge_blocks, run_info(cfg)
    views = read_json(e.inputs.views or out / "record-views.json")["units"] if e.variant == "record_views" else None
    for u in [u for u in materials["units"] if u["pool"] == e.pool][:e.limit or None]:
        if views is None:
            us, arms = stem_units(lm, e, u, donor[u["unit_id"]], templates, stem_only), lambda x: stem_arms(lm, x, stem_only)
        else:
            us, arms = view_units(lm, e, u, donor[u["unit_id"]], views[u["unit_id"]], templates, stem_only), view_arms
        run_study(lm, Study(e.name, lambda: us, arms, reader(lm), COLUMNS, {"max_new": e.max_new, "batch": e.batch}),
                  out, info)


def TRANSFORM(rows, scores, cfg):
    return (view_modal(rows) if cfg.study.variant == "record_views" else rows), scores


def candidate_sites(cfg: DictConfig, out: Path) -> None:
    from src.models import load_model

    e = cfg.study
    materials, templates = _inputs(e)
    ctx = _LeaderUnits(load_model(cfg.model), materials)
    n = len(ctx.lm.layers)
    name_layers = [l for l in e.layers.name if l < n]
    time_layers = [l for l in e.layers.time if l < n]
    info = run_info(cfg)

    def units():
        for u in ctx.pool(e.pool, e.limit):
            uid = u["unit_id"]
            changes = sorted(LH.time_pairs(u)[0], key=lambda pair: LH.stable_hash(RECORDED_TIME_SITE_HASH_KEY, uid, *pair))
            for arm, span, layers, b, d, source, target in (
                [("name_site", "H_A", name_layers, b, 0, "aswap", "N") for b in LH.decades_of(u["recipient"], "A")]
                + [("time_site", "R", time_layers, b, d, "td", u["recipient"]["pattern"][d]) for b, d in changes[:4]]
            ):
                p = ctx.prompt(uid, ("rec", b))
                yield Unit(f"{uid}|{arm}|{b}|{d}", uid, p["input_ids"], labels={"source": target},
                           columns={"form": "leader_record", "time": b, "source_time": d},
                           data={"site": span, "layers": layers, "positions": p[span],
                                 "arm": arm, "source": (source, d), "names": LH.inventory(u)})

    def arms(u):
        d = u.data
        states = ctx.states(u.subject, d["source"], d["site"], d["layers"])
        return [set_state(f"{d['arm']}@{layer}", {layer: v}, d["positions"], source=d["arm"], layer=str(layer))
                for layer, v in states.items()]

    def answer(u, tokens, done):
        r = AT.read_answer(ctx.lm, tokens, done, u.data["names"])
        return {"text": r["text"], "done": done, "identity": r["id"],
                "missing": "mode_violation" if r["mode_violation"] else None}

    def select(rows, scores, estimates):
        curves = {s: {int(r["by"]["layer"]): r["estimate"] for r in estimates.to_dict("records")
                      if r["by"]["source"] == s and r["estimate"] is not None}
                  for s in ("name_site", "time_site")}
        if not all(curves.values()):
            return {}, False
        name, _ = _rule_name_site_layer(curves["name_site"])
        return {"name_site_layer": name, "time_site_layer": _argmax_early(curves["time_site"])}, True

    st = Study(e.name, units, arms, answer, engine={"max_new": e.max_new, "batch": e.batch})
    est = ({"name": "source_hit", "value": "hit:source", "arm": {"source": ["name_site", "time_site"]},
            "by": ["model", "form", "source", "layer"]},)
    selections = screen_confirm(ctx.lm, [Screen("sites", lambda _: st, select, "candidate_sites", est,
                                                {"name_layers": name_layers, "time_layers": time_layers})],
                                lambda _: None, out, info, B=e.B, seed=e.seed)
    if selections["sites"].passed:
        (out / "site.json").write_text(dumps({**selections["sites"].chosen, "frames": templates}))


STAGES = {"donors": donors, "views": donors, "run": run, "candidate_sites": candidate_sites}
