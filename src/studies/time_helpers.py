"""Year-state clamps, tenure geometry and frame fitting rules for time studies."""
from __future__ import annotations

import re
from functools import partial
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from src.core.known import PLANNING_RELATIONS
from src.core.stats import boot
from src.interventions import INPUT, Patch, capture
from src.interventions.hooks import device_of
from src.methods import das
from src.methods.controls import random_basis
from src.methods.patching import patches, recorded
from src.study.arms import Arm
from src.utils.formats import read_json


YEAR_LO, YEAR_HI, OPEN_SPAN = 1990, 2024, 4
INF = float("inf")
HELD = {"asked", "other_holder", "applicability_uncertain"}


WINDOW_COLUMNS = {"host_kind": str, "time_w": int, "gold_by_year": dict, "window_holders": list,
                  "natives": dict, "references": list}
WINDOW_ARM = re.compile(r"window[+-]\d+@\w+")


def window_host_maps(rows) -> dict:
    """(model, unit) -> the host (kind, gold, time, T_w, gold by year, references) and its map {year: the history's
    holder the window write at that year names, or None}, with the window rows by year."""
    out = {}
    for (m, u), g in rows.groupby(["model", "unit"], sort=False):
        x = g.iloc[0]
        G = {int(y): h for y, h in (x.get("gold_by_year") or {}).items()}
        held = {h for h in G.values() if h}
        win = g[g["arm"].map(lambda a: bool(WINDOW_ARM.fullmatch(str(a))))]
        mp = {int(y): (i if i in held and m_ is None else None) for y, i, m_ in zip(win["source_time"], win["identity"], win["missing"])}
        out[(m, u)] = {"kind": x["host_kind"], "gold": (x["labels"] or {}).get("gold"), "year": int(x["time"]),
                       "T_w": None if x["time_w"] is None else int(x["time_w"]), "G": G, "map": mp,
                       "window_holders": set(x.get("window_holders") or ()),
                       "refs": list(x.get("references") or []), "rows": dict(zip(win["source_time"].astype(int), win.index)),
                       "natives": {int(y): c for y, c in (x.get("natives") or {}).items()}, "history": x["history"],
                       "subject": x["subject"], "model": m}
    return out


def dated_prompt(model, text, year, candidates):
    from os.path import commonprefix

    p = model.tokenize(text, {"time": str(year)})
    ids = list(p.input_ids)
    conts = {h: model.continuation_ids(ids, c) for h, c in candidates.items()}
    return p, ids, conts, commonprefix(list(conts.values()))


def learned_prompt(model, q):
    """Dated input, candidate continuations, and time, read and shared answer-prefix positions."""
    p, ids, conts, prefix = dated_prompt(model, q.text, q.columns["time"], q.candidates)
    a, b = p.spans["time"]
    sites = {"Y": list(range(a, b)), "R": list(range(b, len(ids))),
             "C": list(range(len(ids), len(ids) + len(prefix)))}
    return ids, conts, prefix, sites


def adapter_reuse_inputs(cfg, block):
    """Bind the saved date-swap pairs to the acquisition checkpoint and trained-format queries."""
    root = Path(cfg.adapters) / f"block{block}" / "acquisition"
    replay = Path(cfg.pairs) / "order" / str(block) / "acquisition"
    query = root / "internal" / "queries.json"
    trained = {q["question_id"]: q for q in read_json(query)}
    pairs = []
    for pair in read_json(replay / "pairs.json"):
        if pair["template"] != "Q1":
            continue
        number = pair["queries"]
        person = [trained[q["source_question_id"]] for q in number]
        for n, p in zip(number, person, strict=True):
            if (any(n[k] != p[k] for k in ("year", "subject_id", "period", "gold", "holders", "template_id"))
                    or n["person_target_ids"] != p["target_ids"]):
                raise ValueError(f"query does not match the saved acquisition materials: {p['question_id']}")
        pairs.append({"number": number, "person": person})
    return root / "adapter.pt", pairs


def adapter_reuse_prompt(model, query, form):
    """Re-tokenize the saved chat and derive the first-divergent readout and intervention sites."""
    values = {h: h if form == "person" else h.removeprefix("Person ") for h in query["holders"]}
    q, ids, conts, prefix = dated_prompt(model, query["text"], query["year"], values)
    if ids != query["prompt_ids"] or conts != query["target_ids"]:
        raise ValueError(f"chat tokens differ from saved query {query['question_id']}")
    k = len(prefix)
    if len(conts) != 2 or any(len(c) <= k or c[k] == model.end_of_turn_id for c in conts.values()):
        raise ValueError(f"no distinct value tokens in {query['question_id']}")
    a, b = q.spans["time"]
    if form == "person":
        C = tuple(range(len(ids), len(ids) + k))
        if not C:
            raise ValueError(f"no trained-format prefix in {query['question_id']}")
        sites = {"C": C, "C_last": C[-1:]}
    else:
        sites = {"R": tuple(range(b, len(ids)))}
    return tuple(ids + prefix), conts, k, (a, b), sites


def held_identity(native):
    """The one holder a native answer names when its category is a held one, else None."""
    ids = native.get("ids") or []
    category = native.get("category")
    return ids[0] if len(ids) == 1 and PLANNING_RELATIONS.get(category, category) in HELD else None


def tenure(gold_by_year, holder, anchor):
    """(start, end) of the holder's run of consecutive gold years around `anchor` within 1990-2024, or None."""
    if gold_by_year.get(anchor) != holder or not YEAR_LO <= anchor <= YEAR_HI:
        return None
    s = e = anchor
    while s - 1 >= YEAR_LO and gold_by_year.get(s - 1) == holder:
        s -= 1
    while e + 1 <= YEAR_HI and gold_by_year.get(e + 1) == holder:
        e += 1
    return s, e


def written_years(gold_by_year, holder, anchor, away):
    """Tenure, midpoint capped for open spans, and farthest year with ties to the earlier year."""
    t = tenure(gold_by_year, holder, anchor)
    if t is None:
        return None
    s, e = t
    open_ended = e == YEAR_HI
    mid = (s + (min(s + OPEN_SPAN, YEAR_HI) if open_ended else e)) // 2
    far = None if away is None else min(range(s, e + 1), key=lambda y: (-abs(y - away), y))
    return {"holder": holder, "anchor": anchor, "away": away, "tenure": [s, e], "mid": mid, "far": far}


def scan_side(gold_by_year, wy, t_w, gold):
    """T_w-side geometry of a gold tenure."""
    if wy is None or t_w is None or t_w == wy["anchor"]:
        return None
    s, e0 = wy["tenure"]
    sg = 1 if t_w > wy["anchor"] else -1
    e = e0 if sg > 0 else s
    y, ep = e + sg, None
    while y in gold_by_year:
        if gold_by_year[y] is not None and gold_by_year[y] != gold:
            ep = y
            break
        y += sg
    m = wy["mid"]
    seg = sorted((x for x in gold_by_year if min(m, t_w) <= x <= max(m, t_w)), key=lambda x: sg * x)
    return {"sg": sg, "e": e, "e_plus": ep, "segment": seg, "T_w": t_w}


def tenures(G):
    """Chronological gold tenures [[holder, start, end]]; years without a holder break runs."""
    out = []
    for y in sorted(G):
        g = G[y]
        if g and out and out[-1][0] == g and out[-1][2] == y - 1:
            out[-1][2] = y
        elif g:
            out.append([g, y, y])
    return out


def tenure_rank(tn, h, y):
    c = [i for i, (g, s, e) in enumerate(tn) if g == h]
    return min(c, key=lambda i: (0 if tn[i][1] <= y <= tn[i][2] else min(abs(y - tn[i][1]), abs(y - tn[i][2])), i)) if c else None


def reference_geometry(G, w):
    """Geometry of the reference wrong-period row w on history G."""
    wy = written_years(G, w["gold"], w["year"], w["T_w"])
    sd = scan_side(G, wy, w["T_w"], w["gold"])
    if sd is None:
        return None
    g = (sd["sg"] * (sd["e_plus"] - sd["e"]) - 1) if sd["e_plus"] is not None else 0
    return {"sg": sd["sg"], "e": sd["e"], "e_plus": sd["e_plus"], "g": g, "m_g": wy["mid"], "T_w": w["T_w"], "gold": w["gold"],
            "tenure": wy["tenure"]}


def boundary(mp, geo, T_ref, t_of=None, lo_y=None, hi_y=None, g=None, *, brackets=False):
    """Fit the gold-to-other step over valid cells on the oriented time coordinate."""
    t_of = t_of or (lambda y: geo["sg"] * (y - geo["e"]))
    lo_y = geo["m_g"] if lo_y is None else lo_y
    hi_y = geo["T_w"] if hi_y is None else hi_y
    g = geo["g"] if g is None else g
    a_, b_ = sorted((t_of(lo_y), t_of(hi_y)))
    D = sorted((t_of(y), y) for y, m in mp.items() if m is not None and a_ <= t_of(y) <= b_)
    if not D:
        return {"insufficient": "no valid cell"}
    if len(D) == 1:
        return {"insufficient": "one valid cell"}
    t = [x for x, _ in D]
    c = [int(mp[y] == geo["gold"]) for _, y in D]
    cands = [t[0] - 0.5] + [(p + q) / 2 for p, q in zip(t, t[1:])] + [t[-1] + 0.5]
    L = [sum(1 for ti, ci in zip(t, c) if (ti > b and ci == 1) or (ti < b and ci == 0)) for b in cands]
    mn = min(L)
    B = [b for b, l in zip(cands, L) if l == mn]
    dz = lambda b: 0.5 - b if b < 0.5 else 0.0 if b <= g + 0.5 else (g + 0.5) - b
    left, right = t[0] - 0.5 in B, t[-1] + 0.5 in B
    d_lo, d_hi = min(dz(b) for b in B), max(dz(b) for b in B)
    if left:
        d_hi = INF
    if right:
        d_lo = -INF
    tT, b_lo, b_hi = t_of(T_ref), min(B), max(B)
    wrong = "yes" if b_hi < tT else "no" if b_lo > tT else "undetermined"
    fit = {"B": B, "hull": [b_lo, b_hi], "misfit": mn, "delta": [d_lo, d_hi], "left_open": left, "right_open": right,
            "T_wrong_side": wrong, "overshoot": [tT - b_hi, tT - b_lo], "zone_in_domain": t[0] <= 0 and t[-1] >= g + 1,
            "n_valid": len(D), "transitions": [[p[0], q[0]] for p, q in zip(D, D[1:]) if mp[p[1]] != mp[q[1]]]}
    if brackets:
        i, j = cands.index(b_lo), cands.index(b_hi)
        fit["brackets"] = t[i - 1] if i else -INF, t[j] if j < len(t) else INF
    return fit


def wrong_period_target(gold, correct, year, holder, answer):
    """Nearest eligible year of the named holder and the gold holder's elicitation stratum."""
    years = (y for y, g in gold.items() if g == answer and y != year)
    return {"T_w": min(years, key=lambda y: (abs(y - year), y), default=None),
            "stratum": "known" if holder in correct.values() else "not_elicited"}


def year_states(model, prompt: Sequence[int], Y: Sequence[int], year_ids: Sequence[Sequence[int]], batch: int = 64):
    """(embeddings [k, |Y|, d], block outputs [n_layers, k, |Y|, d]) float32 of k year variants of the prompt."""
    head = list(prompt[:max(Y) + 1])
    embs, outs = [], []
    for s0 in range(0, len(year_ids), batch):
        variants = []
        for ids in year_ids[s0:s0 + batch]:
            v = list(head)
            for p, t in zip(Y, ids):
                v[p] = t
            variants.append(v)
        states = capture(model, variants, list(Y), include_input=True)
        embs.append(states[0]); outs.append(states[1:])
    return torch.cat(embs), torch.cat(outs, 1)


def year_mean(model, prompt, Y, year_ids):
    """Mean over the given years of the year-position embeddings [|Y|, d] and block outputs [n_layers, |Y|, d]."""
    if not year_ids:
        raise ValueError("no year to average")
    emb, states = year_states(model, prompt, Y, year_ids)
    return emb.mean(0), states.mean(1)


def year_clamp(Y: Sequence[int], emb: torch.Tensor, states: torch.Tensor) -> list[Patch]:
    """Patches setting Y to emb at the block-0 input and to states[l] at every block output l."""
    Y = tuple(Y)
    return [Patch(INPUT, Y, emb, "set")] + [Patch(l, Y, states[l], "set") for l in range(len(states))]


def layer_map(name, positions, maps, writes, *, op, kind=None, anchor=None, missing=None, **columns):
    """A live map with optional layer-wise matching to the last write of an anchor in this unit."""
    def build(rec, measured):
        if missing:
            return missing
        targets = {r["layer"]: r for r in writes[anchor]} if measured is not None else {}
        writes[name] = rec
        fns = {l: recorded(fn(targets.get(l)), rec, layer=l) for l, fn in maps.items()}
        return patches(fns, positions), ()

    return Arm(name, op=op, role="control" if kind else "treatment", build=build,
               columns={"op": op, **columns}, control_of=anchor, control_kind=kind)


def futility(model, change: list[dict], every: list[dict], *, seed: int, pad: int, B: int = 2000, chunk: int = 32):
    """Development check of hard-frame lift over a random frame and soft-frame cross-entropy."""
    if not change:
        return None
    batches = lambda xs: [xs[i:i + chunk] for i in range(0, len(xs), chunk)]
    src = lambda xs, layers: {l: torch.stack([x["sources"][l] for x in xs]) for l in layers}

    @torch.no_grad()
    def run(xs, ops, layers, hits=None):
        return das.interchange_logprob(model, ops, [x["prompt"] for x in xs], [x["cont"] for x in xs],
                                       [x["positions"] for x in xs], src(xs, layers), pad, hits=hits)

    def check(F: das.Frames, with_lift: bool = True) -> dict:
        F.cache(detach=True)
        ce = sum(float(-run(xs, F.ops(), F.layers).sum()) for xs in batches(every)) / max(1, sum(len(x["cont"]) for x in every))
        F.cache(detach=False)
        if not with_lift:
            return {"ce_dev": ce}
        bases = F.bases()
        rnd = {l: random_basis(Bl.shape[1], int(Bl.shape[0]), seed, l) for l, Bl in bases.items()}
        per = {}
        for name, bs in (("learned", bases), ("random", rnd)):
            ops = {l: partial(das.interchange_projected, basis=Bl.to(device_of(model)))
                   for l, Bl in bs.items()}
            for xs in batches(change):
                hits = []
                run(xs, ops, list(bs), hits)
                for x, h in zip(xs, hits):
                    per.setdefault(x["unit"], {}).setdefault(name, []).append(float(h))
        diffs = np.array([np.mean(v["learned"]) - np.mean(v["random"]) for _, v in sorted(per.items())])
        lift, lo, hi = boot(diffs, B, seed)
        hit = np.mean([h for x in per.values() for h in x["learned"]])
        return {"ce_dev": ce, "hit_learned": float(hit), "lift": lift, "lift_ci": [lo, hi], "widths": {l: int(b.shape[0]) for l, b in bases.items()}}
    return check


def stack(xs: list[dict], layers) -> dict:
    """One fit batch of examples ({prompt, cont, positions, sources {layer: [|R|, d]}})."""
    return {"prompts": [x["prompt"] for x in xs], "conts": [x["cont"] for x in xs], "positions": [x["positions"] for x in xs],
            "sources": {l: torch.stack([x["sources"][l] for x in xs]) for l in layers}}


def fit_and_save(model, out: Path, fid: str, layers, batches: list, example, cfg, *, change=(), every=(), spans=None,
                 **meta) -> None:
    """Fit, save and log one frame, with an optional check on development examples."""
    from src.utils.formats import append_jsonl
    if not batches:
        return append_jsonl(out / "fits.jsonl", {"id": fid, "unavailable": "no training example"})
    spec = das.FitSpec(**{**{k: cfg[k] for k in das.FitSpec.__dataclass_fields__ if k in cfg}, "seed": int(meta["seed"])})
    pad = model.end_of_turn_id
    check = futility(model, list(change), list(every), seed=int(cfg.check_seed), pad=pad) if cfg.futility else None
    bases, log = das.fit(model, layers, lambda u: stack([example(t) for t in batches[u % len(batches)]], layers), spec, pad=pad,
                         check=check, spans=spans)
    meta = {"id": fid, **meta, "layers": layers, "widths": {l: int(B.shape[0]) for l, B in bases.items()},
            "fit_status": log["status"], "stopped_at": log["stopped_at"], "checks": log["checks"],
            "loss_last": log["loss"][-1:], "training_hit_last_batch": log["hit"][-1], "seconds": log["seconds"]}
    das.save(out / "frames", fid, bases, meta)
    append_jsonl(out / "fits.jsonl", {k: meta[k] for k in ("id", "widths", "fit_status", "stopped_at", "examples")})
