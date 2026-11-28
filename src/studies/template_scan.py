"""Cross-form frame writes, scan maps and pre-read span transplants."""
from __future__ import annotations

import sys
from collections import defaultdict
from functools import cache, lru_cache, partial
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from src.core import table
from src.core.known import saved_answer
from src.core.answer.classify import MentionParser, classify_conflict, inventory_support, surface_banks
from src.core.answer.resolve import load_names, name_surfaces
from src.data.history import identity_names, memberships, read_support
from src.interventions import capture
from src.interventions.hooks import dtype_of
from src.methods import controls, patching
from src.studies.time_helpers import held_identity, layer_map
from src.study import plans, units as su
from src.study.runner import Study, Unit, estimate, run_info, run_study
from src.utils.formats import dumps
from src.utils.hashing import seeded_int, seeded_key

KINDS = ("wp", "correct", "ne", "h4")       # wrong-period (known), matched correct, not elicited, discordant forms
KIND_OF = {"wrong_period_known": "wp", "matched_correct": "correct", "not_elicited_one": "ne", "not_elicited": "ne"}
FORMS = ("P0", "P1")
PLAN_SEED = 20261023
FRAME_TAG = "BDAS-MT@band"
COLUMNS = {"value": float, "host_kind": str, "source_form": str, "top_margin": float}


def _scan_arm(y, control=None, slot="a"):
    return f"donor-{slot}-y{y}-{control}:{FRAME_TAG}-s104" if control else f"donor-{slot}-y{y}:{FRAME_TAG}"


def _ident(a):
    """The one holder an arm's answer names (usable answers only)."""
    return a["ids"][0] if a and not a["mode_violation"] and not a["collision"] and len(a["ids"]) == 1 else None


def _template_map(row, f, historical):
    """{year: the history's holder the scan write at that year names, or None}; the year-last map of a non-discordant
    host falls back to the year scan's map."""
    by = {a["arm"]: a for a in row["templates"][f]["arms"]}
    H = {g for g in row["scan"]["oracle"].values() if g}
    cur = {y: i if (i := _ident(by.get(_scan_arm(y)))) in H else None for y in row["scan"]["years"]}
    hist = historical.get(row["state_id"], {}).get("a") if f == "P1" and row["host_kind"] != "h4" else None
    hist = {y: i if i in H else None for y, i in (hist or {}).items()}
    return {y: cur.get(y) if cur.get(y) is not None else hist.get(y) for y in set(cur) | set(hist)}


# ---------------- positions and writes ----------------

def z_positions(pos) -> list[int]:
    """Contiguous pre-read span ending at the last subject token."""
    start = max(pos.year) + 1 if max(pos.year) < min(pos.subject) else pos.body_start
    return list(range(start, max(pos.subject) + 1))


def aligned_z(host, source):
    """(host Z positions, source Z positions) of the common token suffix of the two Z spans (it must hold the full
    subject), or (None, why)."""
    hp, sp = z_positions(host), z_positions(source)
    if len(host.year) != len(source.year):
        return None, "Z year token count differs"
    n = 0
    for a, b in zip(reversed([host.input_ids[p] for p in hp]), reversed([source.input_ids[p] for p in sp])):
        if a != b:
            break
        n += 1
    if n < max(len(host.subject), len(source.subject)):
        return None, "Z no common suffix including the full subject"
    return (hp[-n:], sp[-n:]), None


# ---------------- planning ----------------

def pairs_from_known(rows) -> dict:
    """{state_id: {P0, P1: {category, ids}, applicability}} from planning_labels rows of both forms."""
    out = defaultdict(dict)
    for r in rows:
        t = {"year_first": "P0", "year_last": "P1"}.get(r.get("form"))
        if t:
            answer = saved_answer(r)
            out[r["state"]][t] = {"category": answer["category"], "ids": answer["identity_ids"]}
            out[r["state"]].setdefault("applicability", {"applicable_ids": list(r.get("applicable") or [])})
    return {s: p for s, p in sorted(out.items()) if "P0" in p and "P1" in p}


def coapplicable(a, b, applicability) -> bool:
    qa, qb = held_identity(a), held_identity(b)
    return (a.get("category") == b.get("category") == "correct" or
            bool(qa and qb and {qa, qb} <= set(applicability.get("applicable_ids", []))))


def select_h4(key, rows, pairs, existing) -> list:
    """Per subject one state (seeded) whose year-first and year-last answers name different, not co-applicable
    holders."""
    by = defaultdict(list)
    for sid, p in pairs.items():
        qa, qb = held_identity(p["P0"]), held_identity(p["P1"])
        if sid in rows and sid not in existing and qa and qb and qa != qb and not coapplicable(p["P0"], p["P1"], p["applicability"]):
            by[rows[sid]["subject_id"]].append(sid)
    return [min(v, key=lambda s: seeded_key(PLAN_SEED, key, "tys-h4", s)) for _, v in sorted(by.items())]


def panel(key, hosts, pairs) -> set:
    """The Z-control panel: every discordant host and, as many again, concordant hosts of the other kinds in
    proportion to their discordant counts (seeded; shortfalls backfilled)."""
    disc, conc = defaultdict(list), defaultdict(list)
    for h in hosts:
        p = pairs.get(h["state_id"], {})
        a, b = held_identity(p.get("P0", {})), held_identity(p.get("P1", {}))
        if h["kind"] == "h4" or (a and b and a != b):
            disc[h["kind"]].append(h["state_id"])
        elif a and a == b:
            conc[h["kind"]].append(h["state_id"])
    n, base = sum(map(len, disc.values())), sum(len(disc[k]) for k in KINDS[:3])
    quotas = {k: n * len(disc[k]) / base if base else n / 3 for k in KINDS[:3]}
    targets = {k: int(v) for k, v in quotas.items()}
    for k in sorted(targets, key=lambda k: (-(quotas[k] - targets[k]), k))[:n - sum(targets.values())]:
        targets[k] += 1
    order = lambda s: seeded_key(PLAN_SEED, key, "tys-zpanel", s)
    chosen, rest = [], []
    for k in KINDS[:3]:
        c = sorted(conc[k], key=order)
        chosen += c[:targets[k]]
        rest += c[targets[k]:]
    return {s for v in disc.values() for s in v} | set(chosen) | set(sorted(rest, key=order)[:n - len(chosen)])


def schedule(sp, kind, config):
    """The written years of a host: cross-form points (o2), Z points, the discordant host's control points and
    second donors, and for a matched correct host the nearest other-holder year on each side (cross-form too)."""
    c, years, oracle = sp["T"], set(sp["years"]), sp["oracle"]
    points = lambda offsets: sorted(c + d for d in offsets if c + d in years)
    out = {**sp, "kind": kind, "schedule": config["name"]}
    if kind == "ne":
        out["slot_b"] = points(config["slot_b"]["ne"])
    if kind == "h4":
        out.update(dose=points(config["dose"]["h4"]), rand=points(config["rand"]["h4"]), slot_b=points(config["slot_b"]["h4"]))
    out.update(o2=points(config["o2"]), z=points(config["z"]))
    other = [y for y in years if oracle.get(y) and oracle.get(y) != oracle.get(c)]
    sides = [max((y for y in other if y < c), default=None), min((y for y in other if y > c), default=None)]
    out["non_gold"] = [y for y in sides if y is not None] if kind == "correct" else []
    out["xmatch"] = sorted(set(out["o2"]) | set(out["non_gold"]))
    return out


def arm_specs(sp, kind, in_panel) -> list[dict]:
    """The writes of a host per form (`form`), in run order: the scan (year-first; year-last only for discordant
    hosts, else their second donors), repeated year-last writes, cross-form writes, orthogonal doses and Z swaps."""
    scan = [{"name": _scan_arm(y), "family": "scan", "op": "donor", "slot": "a", "year": y} for y in sp["years"]]
    scan += [{"name": _scan_arm(y, None, "b"), "family": "scan", "op": "donor", "slot": "b", "year": y} for y in sp.get("slot_b", [])]
    scan += [{"name": _scan_arm(y, op), "family": "scan", "op": op, "slot": "a", "year": y, "control_of": _scan_arm(y)}
             for op in ("dose", "rand") for y in sp.get(op, [])]
    out = [{**a, "form": "P0"} for a in scan]
    out += [{**a, "form": "P1"} for a in scan if kind == "h4" or (kind == "ne" and a["slot"] == "b")]

    def add(family, year, host, source=None, **kw):
        out.append(dict(name=f"{family}-y{year}-{source or host}-to-{host}", family=family, year=year, form=host,
                        source_form=source or host, **kw))
    if kind != "h4":
        for y in sp["o2"]:
            add("rep", y, "P1")
    for y in sp["xmatch"]:
        for host in FORMS:
            for source in FORMS:
                add("xmatch", y, host, source)
    if in_panel:
        for y in sp["z"]:
            for t in FORMS:
                add("orth", y, t)
    for host, source in (("P0", "P1"), ("P1", "P0")):
        add("ztrans", sp["T"], host, source)
        if in_panel:
            add("zctl", sp["T"], host, source, control_of=f"ztrans-y{sp['T']}-{source}-to-{host}")
    return out


def build_hosts(key, scan_rows, row_by_id, by_history, pairs, config, limit):
    """The scan's wrong-period, matched correct and not-elicited hosts (their scan years and donors) and the discordant
    hosts of the planning labels, each with its schedule, panel membership and writes."""
    by_unit = defaultdict(list)
    for r in scan_rows:
        by_unit[r["unit"]].append(r)
    hosts = []
    for sid, rs in sorted(by_unit.items()):
        nat = next((r for r in rs if r.get("arm") == "native"), None)
        if sid not in row_by_id or nat is None or nat.get("host_kind") not in KIND_OF:
            continue
        r0, lab = row_by_id[sid], nat.get("labels") or {}
        G = {int(y): g for y, g in (nat.get("gold_by_year") or by_history[r0["history_id"]]).items()}
        win = [r for r in rs if str(r.get("arm", "")).startswith("window") and r.get("source_time") is not None]
        years = sorted({int(r["source_time"]) for r in win}) or sorted(y for y in G if 1990 <= y <= 2024 and abs(y - r0["year"]) <= 4)
        donors = {int(r["source_time"]): r["source_unit"] for r in win if "~" not in r["arm"] and "/b" not in r["arm"] and r.get("source_unit")}
        hosts.append({"state_id": sid, "kind": KIND_OF[nat["host_kind"]], "donors": donors,
                      "host": {**r0, "gold": lab.get("gold") or r0["gold_id"], "w": lab.get("wp"), "T_w": nat.get("time_w"),
                               "stratum": nat.get("stratum")},
                      "scan": {"T": r0["year"], "years": years, "oracle": G}})
    k = int(config["window"]["k"]["h4"])
    for sid in select_h4(key, row_by_id, pairs, {h["state_id"] for h in hosts}):
        r0, G = row_by_id[sid], by_history[row_by_id[sid]["history_id"]]
        hosts.append({"state_id": sid, "kind": "h4", "donors": {},
                      "host": {**r0, "gold": r0["gold_id"], "w": held_identity(pairs[sid]["P1"]), "T_w": None, "stratum": "discordant"},
                      "scan": {"T": r0["year"], "years": sorted(y for y in G if 1990 <= y <= 2024 and abs(y - r0["year"]) <= k),
                               "oracle": G}})
    chosen = panel(key, hosts, pairs)
    for h in hosts:
        h.update(scan=schedule(h["scan"], h["kind"], config), panel=h["state_id"] in chosen)
        h["arms"] = arm_specs(h["scan"], h["kind"], h["panel"])
    return plans.first_subjects(hosts, limit, lambda h: h["host"]["subject_id"], group=lambda h: h["kind"])


# ---------------- native support ----------------

def support_inputs(e) -> dict | None:
    if not e.inputs.get("support"):
        return None
    support = read_support(e.inputs.support)
    member, caches = memberships(support), list(e.inventory.name_caches)
    labels = {q: label for s in support.values() for q, label in s.labels.items()}
    return {"support": support, "member": member,
            "parser": MentionParser(load_names(member, caches, fallback=identity_names(support))),
            "surfaces": name_surfaces(set(member), caches, fallback=identity_names(support), labels=labels)}


def native_support(q: su.Questions, form: str, r0: dict, native: dict, inputs) -> dict | None:
    """Inventory support metrics of a native answer (scores of every inventory holder's surfaces, margins), or None."""
    if inputs is None:
        return None
    sid, sched = r0["state_id"], q.rows[r0["state_id"]]
    scheduled = {"prompt_id": f"{sid}:{form}", "state_id": sid, "history_id": r0["history_id"], "subject_id": r0["subject_id"],
                 "property_pid": sched["property_pid"], "template_id": form, "year": r0["year"],
                 "applicability": sched["applicability"]}
    response = {"raw_text": native.get("text") or "", "identity_ids": list(native["ids"]), "truncated": native["truncated"],
                "technical_missing": native.get("text") is None}
    try:
        row = classify_conflict(scheduled, response, inputs["parser"], inputs["support"][r0["history_id"]], inputs["member"])
        mentioned = {m["id"] for m in row.get("mentions", []) if m.get("id")}
        holders = list(row["inventory"]) + sorted((set(row["endorsed_ids"]) | mentioned) - set(row["inventory"]))
        prompt = q.ids(sid)
        banks = surface_banks(holders, inputs["surfaces"], lambda x: q.model.continuation_ids(prompt, x))
        texts = [s["surface"] for b in banks.values() for s in b]
        emitted = bool(row["raw_text"]) and row["completion"] not in ("technical_missing", "truncated")
        scored = iter(q.model.score_continuations([prompt], [texts + ([row["raw_text"]] if emitted else [])])[0])
        surfaces = {qid: [{**s, "score": next(scored).sum_logprob} for s in b] for qid, b in banks.items()}
        last = next(scored, None)
        em = None if last is None else {"token_ids": list(last.token_ids), "score": last.sum_logprob}
        m = inventory_support(surfaces, row["inventory"], row["G"], row["U"], row["endorsed_ids"], extra_strings=[em] if em else [])
    except Exception:
        return None
    return {k: m.get(k) for k in ("scores", "abs_margin", "m12")}


# ---------------- run ----------------

def answer_view(row):
    """Answer fields used by the map calculations and saved capture reader."""
    return {"text": row.get("text"), "done": bool(row.get("done")), "truncated": not row.get("done"),
            "ids": row.get("identities", []), "category": row.get("relation", "mode_violation"),
            "mode_violation": row.get("missing") == "mode_violation", "collision": row.get("missing") == "collision"}


def scan_arms(u, qs, states, model, peers, frames, band, valid, prefill, orth, key, donor_key):
    h, f, writes = u.data, u.columns["form"], {}
    sid, q = u.id, qs[f]
    fold = 1 - u.columns["fold"]
    B = frames.bases("band", fold)

    def donors(form, year):
        return sorted((d for d in peers(sid, year) if valid(form, sid, d)),
                      key=lambda d: seeded_key(donor_key, "W2", sid, d))

    for s in (s for s in h["arms"] if s["form"] == f):
        name, family, y, source = s["name"], s["family"], s["year"], s.get("source_form", f)
        anchor, kind, donor, missing, maps = s.get("control_of"), None, None, None, {}
        seed = lambda l, name=name: seeded_int(104, sid, name, l, digits=12)
        pos = q.R(sid)
        if family in ("ztrans", "zctl"):
            pair, missing = aligned_z(q.pos(sid), qs[source].pos(sid))
            if not missing:
                pos, src_pos = pair
                layers = range(len(model.layers))
                if anchor:
                    maps = {l: partial(position_dose, seed=seed(l)) for l in layers}
                else:
                    src = prefill(source, sid)
                    maps = {l: partial(replace_state, source=torch.stack([src[l][p] for p in src_pos])) for l in layers}
        elif B is None:
            missing = "no band frame"
        elif family == "orth":
            anchor = _scan_arm(y) if f == "P0" else f"rep-y{y}-P1-to-P1"
            if any(2 * b.shape[0] > b.shape[1] for b in B.values()):
                missing = "orthogonal complement narrower than frame"
            else:
                maps = {l: partial(layer_dose, seed=seed(l), basis=orth(fold, l)) for l in band}
        else:
            if family == "xmatch":
                candidates = [d for d in peers(sid, y) if all(valid(g, sid, d) and
                              len(qs[g].pos(sid).year) == len(qs[g].pos(d).year) for g in FORMS)]
                old = h["donors"].get(y)
                donor = old if old in candidates else min(
                    candidates, key=lambda d: seeded_key(PLAN_SEED, key, "tys-xmatch", sid, y, d), default=None)
            else:
                slot = int(s.get("slot") == "b")
                donor = next(iter(donors(source, y)[slot:]), None)
            if donor is None:
                missing = "no eligible donor"
            elif not q.aligned(sid, donor, qs[source]):
                missing = "R token ids unaligned"
            elif s.get("op") == "dose":
                maps = {l: partial(layer_dose, seed=seed(l)) for l in band}
            else:
                bases = {l: controls.random_basis(b.shape[1], b.shape[0], 104, l)
                         for l, b in B.items()} if s.get("op") == "rand" else B
                maps = {l: (lambda _, l=l, b=bases[l], source=source, donor=donor:
                            partial(patching.interchange, B=b, source=states[source].get(l, donor))) for l in band}
        if anchor:
            kind = "dose"  # Random-frame swaps also require a completed anchor.
        yield layer_map(name, pos, maps, writes, op=family, kind=kind, anchor=anchor, missing=missing,
                        source_form=source, source_time=y, source_unit=donor)


def position_dose(target, *, seed):
    return partial(controls.gaussian_dose, seed=seed, per_position=target["pos_l2"])


def layer_dose(target, *, seed, basis=None):
    return partial(controls.gaussian_dose, seed=seed, total=target["total_l2"], basis=basis)


def replace_state(_, *, source):
    return partial(patching.set_state, source=source)


def run_scan(cfg: DictConfig, out: Path, year_scan) -> list[dict]:
    from src.models import load_model

    e = cfg.study
    model = load_model(cfg.model)
    frames = su.FramesRun(e.inputs.frames_run, model)
    band = list(e.get("frame_band") or frames.sites["band"])
    qs = {f: su.Questions(model, frames.materials, template=f, read="after_subject",
                          name_caches=list(e.name_caches)) for f in FORMS}
    row_by_id, by_history, correct_by_year = {}, defaultdict(dict), defaultdict(list)
    for r in frames.known.table.itertuples():
        by_history[r.history][int(r.time)] = r.holder
        row_by_id[r.id] = {"state_id": r.id, "subject_id": r.subject, "history_id": r.history, "year": int(r.time),
                           "fold": frames.fold[r.subject], "inner": frames.inner[r.subject], "gold_id": r.holder,
                           "relation": r.relation}
        if r.relation == "asked" and r.holder:
            correct_by_year[int(r.time)].append(r.id)
    pairs = pairs_from_known(su.read_rows(e.inputs.known))
    hosts = build_hosts(e.plan_key, year_scan, row_by_id, by_history, pairs,
                        OmegaConf.to_container(e.schedule, resolve=True), e.get("limit"))

    @cache
    def peers(sid, y):
        r = row_by_id[sid]
        return [d for d in correct_by_year.get(y, []) if row_by_id[d]["fold"] == r["fold"]
                and row_by_id[d]["inner"] != r["inner"] and row_by_id[d]["subject_id"] != r["subject_id"]]

    states = {}
    for f, q in qs.items():
        needed = {d for h in hosts for y in h["scan"]["years"] for d in peers(h["state_id"], y)
                  if q.aligned(h["state_id"], d)}
        needed.update(h["state_id"] for h in hosts)
        states[f] = su.States.capture(model, q, sorted(needed), band, out / f / "states", batch=int(e.batch))

    def units():
        for h in hosts:
            r, sid = h["host"], h["state_id"]
            for f, q in qs.items():
                ids = list(dict.fromkeys(g for g in h["scan"]["oracle"].values() if g in q.canon))
                yield Unit(sid, r["subject_id"], q.ids(sid), dict(zip(ids, q.conts(sid, ids))),
                           {"gold": r["gold"]}, {"form": f, "fold": r["fold"]}, h)

    @cache
    def orth(fold, layer):
        return controls.complement_basis(frames.bases("band", fold)[layer], seeded_int(104, "tys-orth", (fold, layer), digits=12))

    @lru_cache(maxsize=2)
    def prefill(f, sid):
        q = qs[f]
        pos = z_positions(q.pos(sid))
        return {l: dict(zip(pos, acts)) for l, acts in enumerate(
            capture(model, [q.ids(sid)], pos)[:, 0].to(dtype_of(model)).cpu())}

    def valid(f, sid, donor):
        return states[f].has(donor) and qs[f].aligned(sid, donor)

    def arms(u):
        return scan_arms(u, qs, states, model, peers, frames, band, valid, prefill, orth, e.plan_key, e.donor_key)

    def read(u, tokens, done):
        return qs[u.columns["form"]].read(u.id, tokens, done, extra=u.labels.values())

    measurements = out / "measurements"
    study = Study(e.name, units, arms, read, COLUMNS,
                  {"max_new": model.new_tokens(int(e.max_new)), "stop_text": qs[FORMS[0]].stop_text, "batch": int(e.batch)})
    run_study(model, study, measurements, run_info(cfg))
    return capture_index(out, hosts, qs, states, band, support_inputs(e), measurements)


def capture_index(out, hosts, qs, states, band, inputs, measurements):
    """Index native decoder captures, with the same records used to compute scan contrasts."""
    rows = defaultdict(list)
    for r in su.read_rows(measurements / "rows.jsonl"):
        rows[r["unit"], r["form"]].append(r)
    scores = table.score_bank(table.read(measurements / "scores.jsonl", "scores"))
    nested = []
    (out / "captures").mkdir(parents=True, exist_ok=True)
    for h in hosts:
        sid, r = h["state_id"], h["host"]
        rec = {**r, "host_kind": h["kind"], "scan": h["scan"], "panel": h["panel"], "templates": {}}
        for f, q in qs.items():
            rs = rows[sid, f]
            native = next(r for r in rs if r["arm"] == "native")
            nat = {**answer_view(native), "scores": scores.get(native["row"], {})}
            arms = [{**answer_view(a), "arm": a["arm"], "year": a["source_time"],
                     "control_of": a.get("control_of") if a.get("op") != "orth" else None, "source_form": a["source_form"], "source_unit": a.get("source_unit"),
                     "scores": scores.get(a["row"], {})} for a in rs if a is not native and "tokens" in a]
            file = f"captures/{sid.replace(':', '_')}-{f}.npz"
            np.savez_compressed(out / file, **{f"native|L{l}": states[f].get(l, sid).mean(0).numpy() for l in band})
            rec["templates"][f] = {"native": nat, "arms": arms, "captures": {"file": file},
                                   "unavailable": {a["arm"]: a["missing"] for a in rs if "tokens" not in a},
                                   "support": native_support(q, f, r, nat, inputs)}
        a, b = (rec["templates"][f]["native"] for f in FORMS)
        qa, qb = held_identity(a), held_identity(b)
        rec["runtime_stratum"] = ("unresolved" if not qa or not qb else "concordant" if qa == qb else
                                  "co-applicable" if coapplicable(a, b, qs["P1"].rows[sid]["applicability"]) else
                                  "applicability uncertain" if a["category"] == b["category"] == "applicability_uncertain" else
                                  "discordant")
        nested.append(rec)
    (out / "captures-index.jsonl").write_text("".join(dumps(r) + "\n" for r in nested))
    return nested


def historical_maps(year_scan) -> dict:
    """{state_id: {slot: {year: holder}}}: the year scan's first- (a) and second-donor (b) writes per host."""
    out = defaultdict(lambda: {"a": {}, "b": {}})
    for r in year_scan:
        arm = str(r.get("arm", ""))
        if arm.startswith("window") and "~" not in arm and r.get("source_time") is not None:
            out[r["unit"]]["b" if "/b" in arm else "a"][int(r["source_time"])] = r.get("identity") if r.get("missing") is None else None
    return dict(out)


def write_tables(out, nested, year_scan, model):
    """Rows of the native answers, every write and the derived comparisons (map and slot agreement, susceptibility,
    cross-form writes, Z transplants, common-donor agreement)."""
    historical = historical_maps(year_scan)
    rows, scores = [], []
    f0, f1 = FORMS
    for h in nested:
        sid, sp, stratum, forms = h["state_id"], h["scan"], h["runtime_stratum"], h["templates"]
        t = sp["T"]
        base = {"study": "time_write", "config": "templates", "model": model, "unit": sid, "subject": h["subject_id"],
                "history": h["history_id"], "time": t, "fold": h["fold"], "stratum": stratum, "host_kind": h["host_kind"]}

        def emit(arm, form, value=None, year=None, **extra):
            rows.append({**base, "row": len(rows), "arm": arm, "role": "reference", "form": form,
                         "value": float(value) if value is not None else None, "source_time": year,
                         "source_form": None, "top_margin": None, **extra})
            return rows[-1]["row"]

        maps = {f: _template_map(h, f, historical) for f in forms}
        common = {y for y in maps[f0] if maps[f0][y] is not None and maps[f1].get(y) is not None}
        for y in sorted(common):
            agree = maps[f0][y] == maps[f1][y]
            emit("map_agreement", f"{f0}+{f1}", agree, y)
            for shift in (-1, 1):
                if maps[f1].get(y - shift) is not None:
                    emit(f"map_shift:{shift:+d}", f"{f0}+{f1}", float(maps[f0][y] != maps[f1][y - shift]) - (not agree), y)
        nat = {f: held_identity(v["native"]) for f, v in forms.items()}
        by_arm = {f: {a["arm"]: a for a in v["arms"]} for f, v in forms.items()}
        for f, v in forms.items():
            other = f1 if f == f0 else f0
            m = v.get("support") or {}
            row = emit("native", f, role="native", identity=nat[f], value=m.get("abs_margin"),
                       labels={"p0": nat[f0], "p1": nat[f1]}, top_margin=m.get("m12"))
            scores += [{"row": row, "kind": "full", "candidate": q, "value": float(x)} for q, x in (m.get("scores") or {}).items()]
            for a in v["arms"]:
                idx = emit(a["arm"], f, year=a["year"], role="control" if a["control_of"] else "treatment",
                           source_form=a["source_form"], source_unit=a["source_unit"], control_of=a["control_of"],
                           identity=_ident(a), text=a["text"], done=a["done"],
                           missing="unusable answer" if a["mode_violation"] or a["collision"] else None)
                scores += [{"row": idx, "kind": "full", "candidate": q, "value": float(x)} for q, x in a["scores"].items()
                           if x is not None]
            for arm, why in v["unavailable"].items():
                emit(arm, f, role="treatment", missing=why)
            own = f == f0 or h["host_kind"] in ("h4", "ne")
            hist = historical.get(sid, {"a": {}, "b": {}})
            for y in sp.get("slot_b", []):
                if own:
                    a = _ident(by_arm[f].get(f"rep-y{y}-{f}-to-{f}" if f == f1 and h["host_kind"] == "ne" else _scan_arm(y)))
                    b = _ident(by_arm[f].get(_scan_arm(y, None, "b")))
                else:   # the year-last slots of the other hosts are the year scan's
                    a, b = hist["a"].get(y), hist["b"].get(y)
                if a and b:
                    emit("slot_agreement", f, a == b, y)
                    if y in common:
                        emit("slot_minus_map_agreement", f, float(a == b) - (maps[f0][y] == maps[f1][y]), y)
            for family, years, name in (("dose", [y for y in sp.get("dose", []) if y == t], lambda y: _scan_arm(y, "dose")),
                                        ("rand", sp.get("rand", []) if h["host_kind"] != "ne" else [], lambda y: _scan_arm(y, "rand")),
                                        ("orth", sp.get("z", []) if h.get("panel") else [], lambda y: f"orth-y{y}-{f}-to-{f}")):
                for y in years:
                    if nat[f] and name(y) in by_arm[f]:
                        emit(family, f, _ident(by_arm[f][name(y)]) != nat[f], y, role="control", unit=f"{sid}@{y}")
            correct = h["host_kind"] == "correct" and stratum == "concordant" and all(
                vv["native"].get("category") == "correct" for vv in forms.values())
            for y in sp.get("xmatch", []):
                for source in forms:
                    a, target = by_arm[f].get(f"xmatch-y{y}-{source}-to-{f}"), sp["oracle"].get(y)
                    if a is not None and correct and y in sp.get("non_gold", []) and target:
                        emit("cross_write", f, held_identity(a) == target, y, source_form=source, role="treatment",
                             identity=held_identity(a), labels={"written": target}, unit=f"{sid}@{y}")
            if stratum == "discordant":
                a, control = (by_arm[f].get(f"{arm}-y{t}-{other}-to-{f}") for arm in ("ztrans", "zctl"))
                if a is not None and nat[other]:
                    emit("z_transplant", f, held_identity(a) == nat[other], t, source_form=other, role="treatment")
                if control is not None and nat[other] and h.get("panel"):
                    emit("z_control", f, held_identity(control) == nat[other], t, source_form=other, role="control")
                ia, ib = (held_identity(z) if z is not None else None for z in (by_arm[g].get(f"xmatch-y{t}-{f}-to-{g}") for g in forms))
                if ia and ib and nat[f0] and nat[f1]:
                    emit("common_donor_agreement", f, ia == ib, t, source_form=f)
    table.write(out / "rows.jsonl", rows, "rows", COLUMNS)
    table.write(out / "scores.jsonl", scores, "scores")


def run(cfg: DictConfig, out: Path) -> None:
    year_scan = su.read_rows(cfg.study.inputs.year_last_scan_rows)
    write_tables(out, run_scan(cfg, out, year_scan), year_scan, cfg.model.name)


STAGES = {"run": run, "estimate": partial(estimate, module=sys.modules[__name__])}
