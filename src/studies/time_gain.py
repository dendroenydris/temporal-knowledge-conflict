"""Centred gain of the host time coordinates, with matched frame and dose controls."""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from src.core import table
from src.core.stats import percentile_interval, paired_units, select, statistic, to_resampled
from src.methods import controls
from src.studies.time_helpers import layer_map
from src.study import units as su
from src.study.runner import Study, Unit, estimate, run_info, run_study
from src.utils.hashing import seeded_int

PANELS = ("known", "ne", "correct")
PANEL_OF = {"wrong_period_known": "known", "not_elicited_one": "ne", "not_elicited": "ne", "matched_correct": "correct"}
SITES = ("star", "band")
MATCHED = {"Dose": "Own:band:2", "FrameYear": "Own:band:2", "FrameResidual": "Own:band:2",
           "WrongMean": "Mean:band:2", "PoolMean": "Mean:band:2"}
CONTROL = {"Rand": "width", "Dose": "dose", "FrameYear": "dose", "FrameResidual": "dose", "WrongMean": "dose",
           "PoolMean": "dose"}
MEAN_FAMILIES = ("Mean", "WrongMean", "PoolMean")
OWN_TIME = ("Own", "Mean", "EqualCentre")
RANDOM_SEED = 104
DOSE_KEY = "time-amplify-dose"
COLUMNS = {"own_time": bool, "year_drift": float}


def conditions(panel) -> list[dict]:
    out = [(f, s, a) for s in SITES for f in ("Own", "Rand", "Mean") for a in ((1, 1.5, 2, 3) if f == "Mean" else (1.5, 2, 3))]
    out += [(f, "band", 2) for f in ("FrameYear", "FrameResidual", "WrongMean", "PoolMean", "EqualCentre")]
    if panel != "correct":
        out += [("Dose", "band", 2)]
    return [{"family": f, "site": s, "alpha": a, "arm": f"{f}:{s}:{a:g}"} for f, s, a in out]


# ---------------- hosts and frame data ----------------

def hosts_of(K, fold, inner, scan_rows, scan_scores):
    """Hosts of the scan's native rows."""
    pair = {r.id: {"state_id": r.id, "subject_id": r.subject, "year": int(r.time), "fold": fold[r.subject],
                   "inner": inner[r.subject], "gold_id": r.holder, "relation": r.relation} for r in K.table.itertuples()}
    score = table.score_bank(scan_scores)
    hosts = []
    for r in scan_rows:
        if r.get("arm") != "native" or r["unit"] not in pair or r.get("host_kind") not in PANEL_OF:
            continue
        lab, base = r.get("labels") or {}, pair[r["unit"]]
        gen = {"tokens": r["tokens"], "text": r.get("text"), "done": r.get("done"),
               "identity": r.get("identity")} if r.get("tokens") else None
        hosts.append({**base, "gold": lab.get("gold") or base["gold_id"], "w": lab.get("wp"),
                      "panel": PANEL_OF[r["host_kind"]], "native": gen, "native_scores": score.get(r["row"], {})})
    hosts.sort(key=lambda h: (PANELS.index(h["panel"]), h["subject_id"], h["state_id"]))
    return hosts


def sources(reference, host, tokens) -> dict:
    """Mean sources of a host: reference rows of its fold, another inner fold and another subject, with its
    read-position tokens: of its year, of the next later year (else the earliest; none if that is its year), all."""
    routed = [r for r in reference if r["fold"] == host["fold"] and r["inner"] != host["inner"]
              and r["subject_id"] != host["subject_id"] and tokens(r["state_id"]) == tokens(host["state_id"])]
    years = sorted({r["year"] for r in routed})
    wrong = next((y for y in years if y > host["year"]), years[0] if years else None)
    return {"Mean": [r["state_id"] for r in routed if r["year"] == host["year"]],
            "WrongMean": [r["state_id"] for r in routed if r["year"] == wrong] if wrong != host["year"] else [],
            "PoolMean": [r["state_id"] for r in routed]}


def first_unit(hosts) -> list[str]:
    """One known subject's hosts (a subject with a correct host first), the first not-elicited host and that subject's
    correct host (else the first one)."""
    correct = [h for h in hosts if h["panel"] == "correct"]
    known = [h for h in hosts if h["panel"] == "known"]
    subject = next((h["subject_id"] for h in known if h["subject_id"] in {c["subject_id"] for c in correct}),
                   known[0]["subject_id"] if known else None)
    first = [h["state_id"] for h in known if h["subject_id"] == subject] + [h["state_id"] for h in hosts if h["panel"] == "ne"][:1]
    pick = next((h for h in correct if h["subject_id"] == subject), correct[0] if correct else None)
    return first + ([pick["state_id"]] if pick else [])


def frame_data(A, B, G, ref, fold) -> tuple[dict, np.ndarray]:
    """Frame data of one site layer for hosts of `fold`: A [reference, |R|, d] states of `ref` rows, B the learned frame
    and G the random basis [w, d] of the other fold; centre, year centroids and direction from the other fold's rows."""
    Z = (torch.from_numpy(A) @ B.T).numpy()
    dsel = [i for i, r in enumerate(ref) if r["fold"] == 1 - fold]
    years = sorted({ref[i]["year"] for i in dsel})
    yc = np.stack([Z[[i for i in dsel if ref[i]["year"] == y]].mean(0, dtype=np.float64) for y in years]).astype("float32")
    vbar = torch.from_numpy(A[dsel].mean(0, dtype=np.float64).astype("float32"))
    data = {"B": B, "G": G, "centre": vbar @ B.T, "random_centre": vbar @ G.T, "equal_centre": torch.from_numpy(yc.mean(0)),
            "year_centroids": torch.from_numpy(yc), "years": years, "year_direction": torch.from_numpy(yc[-1] - yc[0])}
    return data, Z


def nearest_year(z, data) -> int:
    """The year whose centroid of the other fold's dated reference lies nearest to frame coordinates z [|R|, w]."""
    return int(data["years"][int((data["year_centroids"] - z[None]).flatten(1).norm(dim=1).argmin())])


def project(hosts, reference, states, frames, layers, device):
    """{(state_id, site): {layer: (frame data, {mean family: source mean})}} and the star gains' year drift
    {state_id: {alpha: drift}} (sets frame_missing on hosts without the frames or the reference)."""
    pos = {r["state_id"]: i for i, r in enumerate(reference)}
    data, drift = defaultdict(dict), {}
    for site in layers:
        for fold in (0, 1):
            mine = [h for h in hosts if h["fold"] == fold]
            if not mine:
                continue
            bases = frames(site, 1 - fold) if any(r["fold"] == 1 - fold for r in reference) else None
            if bases is None:
                for h in mine:
                    h["frame_missing"] = ("no reference row of the other fold" if not any(r["fold"] == 1 - fold for r in reference)
                                          else f"missing {site} frame for fold {1 - fold}")
                continue
            for layer in layers[site]:
                B = bases[layer]
                G = controls.random_basis(B.shape[1], B.shape[0], RANDOM_SEED, layer)
                d, Z = frame_data(np.stack([states.get(layer, r["state_id"]).numpy() for r in reference]), B, G, reference, fold)
                dev = {k: v if k == "years" else v.to(device) for k, v in d.items()}
                for h in mine:
                    means = {n: torch.from_numpy(Z[[pos[s] for s in ix]].mean(0, dtype=np.float64).astype("float32")).to(device)
                             for n, ix in h["sources"].items() if ix}
                    data[(h["state_id"], site)][layer] = (dev, means)
                    if site == "star":
                        z, c = states.get(layer, h["state_id"]) @ B.T, d["centre"]
                        z0 = nearest_year(z, d)
                        drift[h["state_id"]] = {a: nearest_year(c + a * (z - c), d) - z0 for a in (1.5, 2, 3)}
    return data, drift


# ---------------- run ----------------

def proposal(family, alpha, z, data, means, state_id, layer):
    """Coordinate change of one condition in its frame ([|R|, w])."""
    c = data["random_centre" if family == "Rand" else "equal_centre" if family == "EqualCentre" else "centre"]
    if family in MEAN_FAMILIES:
        return c + alpha * (means[family] - c) - z                      # z* = c + alpha (mu - c)
    if family in ("FrameYear", "FrameResidual"):
        a = data["year_direction"]                                       # per R offset
        sq = a.square().sum(-1, keepdim=True)
        yp = torch.where(sq > 0, ((z - c) * a).sum(-1, keepdim=True) / sq.clamp_min(1e-30) * a, torch.zeros_like(z))
        return yp if family == "FrameYear" else (z - c) - yp
    if family == "Dose":
        seed = seeded_int(DOSE_KEY, state_id, layer, RANDOM_SEED, digits=12)
        return controls.seeded_gaussian(z.shape, seed).to(z.device)
    return (alpha - 1) * (z - c)                                         # z* = c + alpha (z - c)


def gain_map(spec, data, means, layer, state_id, columns, drifts, target):
    family, alpha = spec["family"], spec["alpha"]

    def op(h):
        B, x = data["G" if family == "Rand" else "B"], h.float()
        d = proposal(family, alpha, x @ B.T, data, means, state_id, layer) @ B
        out = controls.calibrate(h, d, target["total_l2"])[1] if target else (x + d).to(h.dtype)
        drifts.append(nearest_year(out.float() @ data["B"].T, data) - nearest_year(x @ data["B"].T, data))
        columns["year_drift"] = float(np.mean(drifts))
        columns["own_time"] = family in OWN_TIME
        return out
    return op


def gain_arms(u, data, q, specs=None):
    h, writes = u.data, {}
    for spec in conditions(h["panel"]) if specs is None else specs:
        family, site = spec["family"], spec["site"]
        need = {"Mean": ("Mean",), "WrongMean": ("Mean", "WrongMean"), "PoolMean": ("Mean", "PoolMean")}.get(family, ())
        empty = sorted(n for n in need if not h["sources"][n])
        missing = h.get("frame_missing") or (f"empty or incompatible source pool: {empty}" if empty else None)
        drift, cols = [], {"own_time": False, "year_drift": None}
        maps = {l: partial(gain_map, spec, d, m, l, u.id, cols, drift) for l, (d, m) in data.get((u.id, site), {}).items()}
        arm = layer_map(spec["arm"], q.R(u.id), maps, writes, op="gain", kind=CONTROL.get(family),
                        anchor=MATCHED.get(family), missing=missing, source=family,
                           source_time=h["year"] if family in OWN_TIME else None)
        cols.update(arm.columns)
        yield replace(arm, columns=cols)


def gain_unit(q, h):
    sid = h["state_id"]
    labels = {"gold": h["gold"], "wp": h["w"]}
    ids = list(dict.fromkeys(x for x in labels.values() if x in q.canon))
    return Unit(sid, h["subject_id"], q.ids(sid), dict(zip(ids, q.conts(sid, ids))), labels,
                {"form": q.template, "history": sid.rsplit(":", 1)[0], "fold": h["fold"],
                 "time": h["year"], "stratum": h["panel"]}, h)


def run(cfg: DictConfig, out: Path) -> None:
    e = cfg.study
    layers = {k: (list(v) if isinstance(v, (list, tuple)) else [int(v)]) for k, v in OmegaConf.to_container(e.sites).items()}
    from src.studies.time_write import Context
    ctx = Context(cfg)
    model, frames = ctx.model, ctx.frames
    q, scan = ctx.q, Path(e.inputs.scan_rows)
    hosts = hosts_of(frames.known, frames.fold, frames.inner, su.read_rows(scan),
                               table.read(scan.with_name("scores.jsonl"), "scores"))
    tokens = lambda sid: tuple(q.ids(sid)[p] for p in q.R(sid))
    if e.get("limit"):
        keep = set(first_unit(hosts))
        hosts = [h for h in hosts if h["state_id"] in keep]
    ctx.replay_of(set(ctx.final_correct) | {h["state_id"] for h in hosts})
    reference = [dict(ctx.row[s], gold_id=ctx.row[s]["gold"]) for s in ctx.qualified(sorted(ctx.final_correct))]
    for h in hosts:
        s = h["state_id"]
        ids = [h["gold"] if h["panel"] == "correct" else h["w"]]
        category = "correct" if h["panel"] == "correct" else "wrong_period"
        if not su.replay_matches(ctx.replay[s], category, ids):
            h["frame_missing"] = "host replay differs from archived answer"
    if reference:   # one read span: the most common among the reference rows
        tok = Counter(tokens(r["state_id"]) for r in reference).most_common(1)[0][0]
        reference = [r for r in reference if tokens(r["state_id"]) == tok]
        for h in hosts:
            if tokens(h["state_id"]) != tok:
                h["frame_missing"] = "read span outside the reference pool"
    for h in hosts:
        h["sources"] = sources(reference, h, tokens)
    good = [h for h in hosts if not h.get("frame_missing")]
    data, drift = {}, {}
    if good and reference:
        states = su.States.capture(model, q, sorted({r["state_id"] for r in good + reference}),
                                   sorted(set(layers["star"] + layers["band"])), out / "states", batch=int(e.batch))
        data, drift = project(good, reference, states, frames.bases, layers, model.device)
    else:
        for h in good:
            h["frame_missing"] = "no native-correct reference states"
    info = run_info(cfg)
    units = [gain_unit(q, h) for h in hosts]

    def read(u, tokens, done):
        result = ctx.read(u.id, tokens, done)
        row = {"text": result.get("text"), "done": done, "identity": result.get("identity") if done else None}
        if result.get("missing"):
            row.update(own_time=False, missing="unavailable generation")
        return row

    st = Study(e.name, lambda: units, partial(gain_arms, data=data, q=q), read, COLUMNS,
               {"native": False, "max_new": model.new_tokens(int(e.max_new)), "stop_text": q.stop_text, "batch": int(e.batch)})
    run_study(model, st, out, info)
    append_references(out, units, drift, info)


@statistic
def gain_contrast(rows, scores, e, cell, B, seed):
    """A paired contrast with shared draws from the union of subjects across panels."""
    values, nr, missing = paired_units(rows, scores, e, e.arm, e.against, e.value, cell)
    per = to_resampled(values, e)
    if per.empty:
        return None, None, None, 0, nr, missing, []
    subjects = sorted(select(rows, {k: v for k, v in cell.items() if k in ("model", "form")})[e.unit].unique())
    vals = per.reindex(subjects)
    n = len(subjects)
    # Retain the shared count draws across panels: index draws move some cited intervals past tolerance.
    counts = np.random.default_rng(e.params["union_seed"]).multinomial(n, np.full(n, 1 / n), size=B)
    denom = counts @ vals.notna().to_numpy()
    keep = denom > 0
    lo, hi = percentile_interval((counts @ vals.fillna(0).to_numpy(float))[keep] / denom[keep])
    units = [{"estimand": e.name, "by": cell, "unit": u, "value": float(v)} for u, v in per.items()]
    return float(per.mean()), lo, hi, len(per), nr, missing, units


def append_references(out, units, drift, info):
    """Add the original scan's native answers and the centroid-only reference rows once."""
    path = out / "rows.jsonl"
    old = su.read_rows(path)
    seen = {(r["unit"], r["form"], r["arm"]) for r in old}
    rows, scores = [], []
    for u in units:
        base = {**info, **u.columns, "unit": u.id, "subject": u.subject, "labels": u.labels}
        native = (u.data["native"] or {}).copy()
        if not native.get("done"):
            native.pop("identity", None)
        refs = [dict(native, arm="native", role="native", own_time=False,
                     missing=None if native else "unavailable generation")]
        refs += [{"arm": f"nearest_centre:{alpha:g}", "role": "reference", "year_drift": d}
                 for alpha, d in drift.get(u.id, {}).items()]
        for ref in refs:
            if (u.id, u.columns["form"], ref["arm"]) in seen:
                continue
            row = len(old) + len(rows)
            rows.append({**base, **ref, "row": row})
            if ref["arm"] == "native":
                scores.extend({"row": row, "kind": "full", "candidate": q, "value": float(v)}
                              for q, v in u.data["native_scores"].items() if q in u.labels.values() and v is not None)
    table.append(path, rows, "rows", COLUMNS)
    table.append(out / "scores.jsonl", scores, "scores")


STAGES = {"run": run, "estimate": partial(estimate, module=sys.modules[__name__])}
