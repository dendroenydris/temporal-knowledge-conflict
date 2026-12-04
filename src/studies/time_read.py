"""Decode time, other variables and cue geometry from captured model states."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from dataclasses import replace
from functools import cache, lru_cache, partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig

from src.core import table
from src.core.answer.classify import tenure_direction
from src.core.known import saved_answer
from src.core.outcomes import column, compute, decoded, outcome
from src.core.stats import WHERE, percentile_interval, _resample, _slope_terms, boot, cell_rows, statistic
from src.methods.controls import random_basis
from src.methods.probing import (MIN_FIT, RoutedDecoder, calibrate_linear, calibrated_offset, fit_affine, fit_probe,
                                 frame_features, mahalanobis_region, raw_band_features, select_hyperparameter)
from src.studies.time_helpers import learned_prompt
from src.study import plans, units as su
from src.study.arms import NATIVE
from src.study.runner import Study, Unit, estimate, run_info, run_study
from src.utils.formats import sha256_file, write_json
from src.utils.hashing import seeded_int, seeded_key

COLUMNS = {"time_w": int, "direction": int, "w_distance": int, "need_bin": str,
           "ago_n": float, "decoder": str, "site": str, "target": str, "property": str,
           "crossing_year": int, "latest_ids": list, "common_panel": bool}


# ---------------- outcomes and statistics ----------------

@outcome
def absolute_decode_error(rows, scores, target="time", candidate="year"):
    return (decoded(rows, scores, candidate) - column(rows, scores, target)).abs()


@outcome
def exact_year(rows, scores):
    y = decoded(rows, scores, "year")
    gold = rows["labels"].map(lambda v: bool(v and v.get("gold")))
    return y.eq(rows["time"]).astype(float).where(y.notna() & gold)


@outcome
def decode_in_span(rows, scores, lower, upper, candidate="year"):
    y = decoded(rows, scores, candidate)
    return y.between(lower, upper).astype(float).where(y.notna())


@outcome
def directed_offset(rows, scores, candidate="o_tilde", direction_col="direction") -> pd.Series:
    """Decoded offset signed toward the wrong-period holder's nearest tenure."""
    return decoded(rows, scores, candidate) * column(rows, scores, direction_col)


@outcome
def closer_to_wp(rows, scores, candidate="year", time_w_col="time_w") -> pd.Series:
    """1 if |y_hat - T_w| < |y_hat - T|, 0 if >, 0.5 on tie (rounded to 1e-12), NaN without T_w or decode."""
    yh = decoded(rows, scores, candidate).to_numpy(float)
    t = column(rows, scores, "time").to_numpy(float)
    tw = column(rows, scores, time_w_col).to_numpy(float)
    d_tw, d_t = np.round(np.abs(yh - tw), 12), np.round(np.abs(yh - t), 12)
    ok = np.isfinite(yh) & np.isfinite(t) & np.isfinite(tw)
    val = np.where(d_tw < d_t, 1.0, np.where(d_tw > d_t, 0.0, 0.5))
    return pd.Series(np.where(ok, val, np.nan), index=rows.index, dtype=float)


@outcome
def crossed_handover(rows, scores, side="toward", candidate="e", need_col="w_distance",
                     direction_col="direction") -> pd.Series:
    """Indicator that the decoded error crosses the handover toward/away from the wrong-period holder, or their excess."""
    e = decoded(rows, scores, candidate).to_numpy(float)
    need = column(rows, scores, need_col).to_numpy(float)
    s = column(rows, scores, direction_col).to_numpy(float)
    ok = np.isfinite(e) & np.isfinite(need) & np.isfinite(s) & (need > 0)
    tw = (s * e >= need - 0.5).astype(float)
    mr = (-s * e >= need - 0.5).astype(float)
    val = tw if side == "toward" else mr if side == "mirror" else tw - mr
    return pd.Series(np.where(ok, val, np.nan), index=rows.index, dtype=float)


@statistic
def same_year_cross_subject(rows, scores, e, cell, B, seed):
    """Each WP row's decoded offset minus the mean offset of other subjects' pool rows at the same year; one
    union-subject bootstrap redraws WP and pool subjects jointly."""
    a, b = cell_rows(rows, e.arm, cell), cell_rows(rows, e.against, cell, of=e.arm)
    empty = (None, None, None, 0, len(a) + len(b), 0, [])
    if not len(a) or not len(b):
        return empty
    directed = bool(e.params.get("directed", False))

    def frame(r, sign):
        d = pd.DataFrame({"s": r[e.unit].astype(str).to_numpy(), "t": column(r, scores, "time").to_numpy(float),
                          "v": compute(r, scores, e.value).to_numpy(float), "sign": sign})
        d = d[np.isfinite(d["t"]) & np.isfinite(d["v"])]
        return d.assign(t=d["t"].astype(int))
    wp = frame(a, column(a, scores, "direction").to_numpy(float) if directed else 1.0)
    pool = frame(b, 1.0)
    others = pool.groupby("t")["s"].agg(set)
    used = wp[[any(x != s for x in others.get(t, ())) for s, t in zip(wp["s"], wp["t"])]]
    if used.empty:
        return empty
    years = sorted(set(used["t"]))
    pool = pool[pool["t"].isin(years)]
    subjects = sorted(set(used["s"]) | set(pool["s"]))
    grid = lambda f: pool.pivot_table(index="s", columns="t", values="v", aggfunc=f).reindex(
        index=subjects, columns=years).fillna(0.0).to_numpy(float)
    S, N, n = grid("sum"), grid("count"), len(subjects)
    idx = _resample(np.random.default_rng(seed), n, B)
    W = np.vstack([np.ones((1, n)), np.apply_along_axis(np.bincount, 1, idx, minlength=n).astype(float)])
    ui, yi = {s: i for i, s in enumerate(subjects)}, {y: i for i, y in enumerate(years)}
    u, y = used["s"].map(ui).to_numpy(), used["t"].map(yi).to_numpy()
    num, den = (W @ S)[:, y] - W[:, u] * S[u, y], (W @ N)[:, y] - W[:, u] * N[u, y]
    d = used["v"].to_numpy(float)[None] - np.divide(num, den, out=np.full(num.shape, np.nan), where=den > 0)
    sign = np.nan_to_num(used["sign"].to_numpy(float), nan=0.0)
    mask = sign != 0 if directed else np.ones(len(used), bool)
    vals = np.where(mask[None], d * (sign[None] if directed else 1.0), np.nan)
    wp_subs = sorted(set(used["s"]))
    M = (used["s"].to_numpy()[:, None] == np.array(wp_subs)[None]).astype(float)
    fin = np.isfinite(vals)
    tot, cnt = np.where(fin, vals, 0.0) @ M, fin.astype(float) @ M
    sm = np.divide(tot, cnt, out=np.full(tot.shape, np.nan), where=cnt > 0)
    w = np.where(np.isfinite(sm), W[:, [ui[s] for s in wp_subs]], 0.0)
    wsum = w.sum(1)
    est = np.divide((w * np.nan_to_num(sm)).sum(1), wsum, out=np.full(wsum.shape, np.nan), where=wsum > 0)
    ns, nr = int((cnt[0] > 0).sum()), int(mask.sum())
    point = float(est[0]) if ns and np.isfinite(est[0]) else None
    return point, *percentile_interval(est[1:]), ns, nr, len(used) - nr, []


@statistic
def unit_slope(rows, scores, e, cell, B, seed):
    """Per-sampling-unit OLS slope of value on covariate, averaged within `e.unit`, unit percentile bootstrap."""
    a = cell_rows(rows, e.arm, cell)
    if not len(a):
        return None, None, None, 0, 0, 0, []
    keys = ["model", "form", "unit"]
    groups = a[keys].fillna({"model": "", "form": ""})
    if e.params.get("across_forms"):
        groups["form"] = ""
    groups["resampled"] = a[e.unit]
    groups = groups.dropna()
    items = pd.Series(list(groups.itertuples(index=False, name=None)), index=groups.index, dtype=object)
    terms, n_rows, _ = _slope_terms(a.assign(slope_item=items), scores, replace(e, unit="slope_item"), within=True)
    slopes = [(item[-1], cross / var) for item, (n, _, _, var, cross) in terms.items()
              if n >= int(e.params.get("min_points", 2))]
    per = pd.DataFrame(slopes, columns=["unit", "slope"]).groupby("unit")["slope"].mean()
    est, lo, hi = boot(per.to_numpy(float), B, seed)
    u_recs = [{"estimand": e.name, "by": cell, "unit": str(u), "value": float(v)} for u, v in per.items()]
    return est, lo, hi, len(per), n_rows, len(a) - n_rows, u_recs


# ---------------- shared helpers ----------------

def _ridge(train):
    """Ridge decoder (alpha by subject CV) on [(x, year, subject)]; None below six rows."""
    if len(train) < MIN_FIT:
        return None
    X, Y, S = zip(*train)
    hp, _ = select_hyperparameter(np.asarray(X), np.asarray(Y), S, "ridge")
    return fit_affine(np.asarray(X), np.asarray(Y), "ridge", **hp)


def _read_means(model, ids, positions, layers) -> dict[int, np.ndarray]:
    """Mean block output over `positions` per layer, captured live."""
    from src.interventions import capture
    acts = capture(model, [ids], positions, layers=layers)[:, 0]
    return {int(l): acts[i].mean(0).cpu().numpy().astype(np.float64) for i, l in enumerate(layers)}


def _states(cfg, fr, sids, layers, out) -> su.States:
    """Saved states of the frames run when they cover `sids` and `layers`, else captured into this run."""
    st = su.States(fr.run / "states" / fr.form)
    if sids and all(st.has(s) for s in sids) and set(layers) <= set(st.idx.get("layers", [])):
        return st
    from src.models import load_model
    model = fr.model if fr.model is not None else load_model(cfg.model)
    q = fr.questions if fr.model is not None else su.Questions(model, fr.materials, name_caches=fr.caches)
    return su.States.capture(model, q, sorted(set(sids)), layers, out / "states", batch=int(cfg.study.get("batch", 64)))


def _means(st, sid, layers) -> dict:
    return {l: st.get(l, sid).mean(0).numpy() for l in layers}


def _band_means(fr, rows, layers, batch):
    from src.interventions import capture

    st, q = su.States(fr.run / "states" / fr.form), fr.questions
    stored_band = set(layers) <= set(st.idx.get("layers", []))
    by_length = defaultdict(list)
    for r in rows:
        if stored_band and st.has(r.id):
            yield r, _means(st, r.id, layers)
        else:
            by_length[len(q.R(r.id))].append(r)
    for group in by_length.values():
        for i in range(0, len(group), batch):
            part = group[i:i + batch]
            h = capture(fr.model, [q.ids(r.id) for r in part], [q.R(r.id) for r in part],
                        layers=layers, pad_id=fr.model.end_of_turn_id).mean(2).half().cpu().numpy()
            for j, r in enumerate(part):
                yield r, {l: h[k, j] for k, l in enumerate(layers)}


def fit_frame_year(cfg, out):
    """Fit the band-coordinate OLS on correct rows of the host fold, leaving out its inner fold."""
    from src.models import load_model

    e = cfg.study
    fr = su.FramesRun(e.inputs.frames_run, load_model(cfg.model))
    correct, layers, maps = su.correct_states(fr), sorted(fr.sites["band"]), {}
    for fold in sorted(set(fr.fold.values())):
        train_fold = 1 - fold
        fid, bases = fr.frame_id("band", train_fold), fr.bases("band", train_fold)
        if bases is None:
            continue
        if sorted(bases) != sorted(layers):
            raise ValueError(f"{fid}: frame does not match the interchange band")
        rows = [r for r in correct if fr.fold[r.subject] == fold]
        X, y, inner = [], [], []
        for r, means in _band_means(fr, rows, layers, e.batch):
            X.append(frame_features(means, bases, layers))
            y.append(r.time)
            inner.append(fr.inner[r.subject])
        X, y, inner = np.asarray(X), np.asarray(y), np.asarray(inner)
        weights = {}
        for i in {fr.inner[s] for s, f in fr.fold.items() if f == fold}:
            keep = inner != i
            if keep.sum() >= MIN_FIT:
                weights[str(i)] = fit_affine(X[keep], y[keep], "ols").to_vector().tolist()
        if weights:
            maps[fid] = {"weights": weights, "sha256": sha256_file(fr.run / "frames" / f"{fid}.pt")}
    plans.require(maps, "held-out band year maps")
    write_json(out / "decoder.json", maps)


def _emit(recs: list[dict], scores: list[dict], out: Path) -> None:
    for i, r in enumerate(recs):
        r["row"] = i
    table.write(out / "rows.jsonl", recs, "rows", COLUMNS)
    table.write(out / "scores.jsonl", scores, "scores")


def _add_row(recs, scores, row: dict, decodes: dict, layer: int | None = None) -> None:
    scores += [{"row": len(recs), "kind": "decode", "layer": layer, "candidate": c, "value": float(v)}
               for c, v in decodes.items() if v is not None and np.isfinite(v)]
    recs.append(row)


# ---------------- paired_offset ----------------

def _distance_bin(d) -> str:
    if d is None or not np.isfinite(d):
        return "none"
    return "0-1" if d <= 1 else "2-3" if d <= 3 else "4+"


def _known_rows(rows) -> list[dict]:
    """Read primary answer labels, retaining explicitly empty applicable sets."""
    out = []
    for r in rows:
        form = {"year_first": "P0", "year_last": "P1"}.get(r.get("form"), r.get("form"))
        if form not in ("P0", "P1") or r.get("time") is None:
            continue
        if r.get("primary_applicable") is None or r.get("technical"):
            continue
        answer = saved_answer(r)
        out.append({"prompt_id": r["unit"], "state_id": r.get("state") or r["unit"].rsplit(":", 1)[0],
                    "subject_id": r["subject"], "history_id": r["history"], "template_id": form, "year": int(r["time"]),
                    "presentation_class": answer["presentation_class"], "G": r["primary_applicable"],
                    "endorsed_ids": answer["endorsed_ids"], "distance_bin": _distance_bin(r.get("handover_distance")),
                    "row": r.get("row")})
    return out


def _wp_target(row, support) -> dict:
    w, T = row["endorsed_ids"][0], row["year"]
    info = (row.get("WP") or {}).get(w) or tenure_direction(support[row["history_id"]].intervals.get(w, []), T)
    direction, distance = {"past": -1, "future": 1}.get(info["direction"]), info["distance"]
    if direction is None and info["direction"] == "both":
        signs = {p["direction"] for p in (tenure_direction([span], T) for span in info["intervals"])
                 if p["distance"] == distance}
        direction = {"past": -1, "future": 1}.get(next(iter(signs))) if len(signs) == 1 else None
    valid = direction is not None and distance is not None and distance > 0
    return {"T_w": T + direction * distance if valid else None, "direction": direction if valid else None,
            "W_distance": distance}


def _select_pairs(rows, support):
    witnesses, correct = defaultdict(set), defaultdict(list)
    for r in rows:
        if r["presentation_class"] == "correct":
            witnesses[(r["template_id"], r["history_id"])].update(r["endorsed_ids"])
            if len(r["G"]) == 1:
                correct[(r["template_id"], r["subject_id"])].append(r)
    pairs, captures = [], {}
    for r in rows:
        if r["presentation_class"] != "wrong_period" or len(r["G"]) != 1 or len(r["endorsed_ids"]) != 1:
            continue
        matched = [c for c in correct[(r["template_id"], r["subject_id"])] if c["history_id"] == r["history_id"]
                   and c["G"] != r["G"] and abs(c["year"] - r["year"]) <= 2 and c["distance_bin"] == r["distance_bin"]]
        comp = min(matched, key=lambda c: (abs(c["year"] - r["year"]),
                                           seeded_key(json.dumps(c["prompt_id"])))) if matched else None
        pairs.append({"wp_id": r["prompt_id"], "comparator_id": comp and comp["prompt_id"], "subject_id": r["subject_id"],
                      "history_id": r["history_id"], "template_id": r["template_id"], "T": r["year"],
                      "stratum": "known" if r["G"][0] in witnesses[(r["template_id"], r["history_id"])] else "not_elicited",
                      **_wp_target(r, support)})
        captures.update({x["prompt_id"]: x for x in (r, comp) if x})
    return pairs, list(captures.values())


def _crossing_targets(rows, support, scores, window):
    """Wrong-period states with a dated endpoint and year-excluded score support for gold and a rival."""
    valid = defaultdict(set)
    for h, z in support.items():
        for y, v in z.years.items():
            for q in v.applicable:
                valid[h, q].add(y)
    observations = defaultdict(set)
    for r in rows:
        h, f, t = (r[k] for k in ("history_id", "template_id", "year"))
        for q, x in scores.get(r["row"], {}).items():
            if valid.get((h, q)) and t not in valid[h, q] and x is not None and np.isfinite(x):
                observations[h, f, q].add(t)
    out = {}
    for r in rows:
        if r["presentation_class"] != "wrong_period" or len(r["G"]) != 1 or len(r["endorsed_ids"]) != 1:
            continue
        h, f, t = (r[k] for k in ("history_id", "template_id", "year"))
        w, g = r["endorsed_ids"][0], r["G"][0]
        date = min(valid.get((h, w), ()), key=lambda y: (abs(t - y), y), default=None)
        if date is None or date == t or w == g:
            continue
        usable = {q for q, value in scores.get(r["row"], {}).items() if value is not None and np.isfinite(value)
                  and sum(abs(y - t) > window for y in observations[h, f, q]) >= 2}
        if len(usable) >= 2 and g in usable:
            out[r["prompt_id"]] = date
    return out


def _template_means(scan, view, layers):
    filename = view.get("captures", {}).get("file")
    if not filename or not (path := scan / filename).is_file():
        return None
    with np.load(path) as capture:
        return {l: capture[f"native|L{l}"] for l in layers if f"native|L{l}" in capture.files}


def _scan_captures(scan, fr, layers, forms):
    """Correct native rows and features from the template scan."""
    rows = su.read_rows(scan / "captures-index.jsonl")

    def vector(r, form, fold):
        bases = fr.bases("band", fold)
        if bases is None:
            return None
        means = _template_means(scan, r["templates"].get(form, {}), layers)
        return frame_features(means, bases, layers) if means is not None else None

    correct = {form: [r for r in rows if r.get("gold")
                      and r["templates"].get(form, {}).get("native", {}).get("category") == "correct"] for form in forms}
    folds = {r["subject_id"]: int(r["fold"]) for r in rows} | fr.fold
    return correct, vector, folds


def _fit_paired_decoder(correct_by_form, vector, folds, layers):
    """Fit in each fold and calibrate on opposite-fold predictions."""
    models, calibration, subjects = {}, {}, {}
    for form, correct in correct_by_form.items():
        models[form], subjects[form] = {}, {}
        for fold in (0, 1):
            train = [(x, r["year"], r["subject_id"]) for r in correct if r["fold"] == fold
                     and (x := vector(r, form, fold)) is not None]
            if (m := _ridge(train)) is not None:
                models[form][fold], subjects[form][fold] = m, {s for *_, s in train}
        pts = [(r["year"], models[form][1 - r["fold"]].predict(x)[0]) for r in correct
               if 1 - r["fold"] in models[form] and (x := vector(r, form, 1 - r["fold"])) is not None]
        if cal := calibrate_linear([a for a, _ in pts], [p for _, p in pts]):
            calibration[form] = cal
    return RoutedDecoder(models, folds, calibration, subjects, layers)


def _run_paired_offset(cfg: DictConfig, out: Path, info: dict) -> None:
    from src.data.history import read_support
    from src.models import load_model

    e = cfg.study
    fr = su.FramesRun(e.inputs.frames_run)
    layers = [int(l) for l in (e.get("layers") or fr.sites["band"])]
    known_path = Path(e.inputs.known)
    known = _known_rows(table.read(known_path, "rows").to_dict("records"))
    support = read_support(e.inputs.support)
    score_path = known_path.with_name("scores.jsonl")
    score_bank = table.score_bank(table.read(score_path, "scores"))
    crossing = _crossing_targets(known, support, score_bank, int(e.crossing_score_window))
    pairs, captures = _select_pairs(known, support)

    @cache
    def model():
        return load_model(cfg.model)

    @cache
    def questions(form):
        return su.Questions(model(), fr.materials, template=form, read="after_subject", answer_format=e.answer_format)

    @lru_cache(maxsize=128)
    def means(form, sid):
        q = questions(form)
        return _read_means(model(), q.ids(sid), q.R(sid), layers) if sid in q.rows else {}

    def live_vector(r, form, fold):
        bases = fr.bases("band", fold)
        return frame_features(means(form, r["state_id"]), bases, layers) if bases is not None else None

    if e.inputs.get("year_scan_run"):
        correct = {f: [] for f in e.forms}
        trained = {}
        for _, form, cell in _decoder_scan_cells(cfg, fr, out, {"year_scan": "P1", "templates": ()}):
            for r, captured in cell:
                if r["category"] == "correct" and r["gold"]:
                    correct[form].append(r)
                    trained[form, r["state_id"]] = captured
        vector = lambda r, f, k: frame_features(trained[f, r["state_id"]], fr.bases("band", k), layers)
        folds = fr.fold
    elif e.inputs.template_run is None:
        scope = set(fr.known.table["id"])
        correct = {f: [] for f in e.forms}
        for r in known:
            if (r["template_id"] in correct and r["presentation_class"] == "correct" and len(r["G"]) == 1
                    and r["state_id"] in scope):
                correct[r["template_id"]].append({**r, "fold": fr.fold[r["subject_id"]]})
        vector, folds = live_vector, fr.fold
    else:
        correct, vector, folds = _scan_captures(Path(e.inputs.template_run), fr, layers, e.forms)
    dec = _fit_paired_decoder(correct, vector, folds, layers)
    pairs = [p for p in pairs if p["template_id"] in e.forms]
    if e.inputs.template_run is None and not e.inputs.get("year_scan_run"):
        pairs = [p for p in pairs if all(f in dec.models[p["template_id"]]
                                        for f in dec.route(dec.fold(p["subject_id"])))]
    pairs = plans.first_subjects(pairs, e.limit)
    recs, scores = [], []
    if pairs or any(correct.values()):
        for form in e.forms:
            by_id = {r["prompt_id"]: r for r in captures if r["template_id"] == form}

            @cache
            def live(pid):
                r = by_id[pid]
                year = float(r["year"]) if form in dec.calibrations else None
                return dec.decode(r["subject_id"], lambda f: live_vector(r, form, f), form, year)[:2]

            def emit(unit, arm, row, yh, offset, **extra):
                _add_row(recs, scores, {**info, "unit": unit, "subject": row["subject_id"], "history": row["history_id"],
                                        "form": form, "time": int(row["year"]), "arm": arm,
                                        "missing": "no routed decoder" if yh is None else None, **extra},
                         {"year": yh, "o_tilde": offset})

            for pair in (p for p in pairs if p["template_id"] == form):
                wp, comp = by_id[pair["wp_id"]], pair["comparator_id"]
                fields = {"time_w": pair["T_w"], "direction": pair["direction"], "w_distance": pair["W_distance"],
                          "stratum": pair["stratum"], "role": "native"}
                emit(pair["wp_id"], "wp_all", wp, *live(pair["wp_id"]), relation="wrong_period",
                     crossing_year=crossing.get(pair["wp_id"]), **fields)
                if comp:
                    emit(pair["wp_id"], "wp", wp, *live(pair["wp_id"]), relation="wrong_period", **fields)
                    emit(pair["wp_id"], "comparator", by_id[comp], *live(comp), relation="correct", **fields)
            for r in correct[form]:
                yh, offset, _ = dec.decode(r["subject_id"], lambda f: vector(r, form, f), form, float(r["year"]))
                emit(r["state_id"], "pool", r, yh, offset, relation="correct", role="reference")
    if e.inputs.template_run is None:
        plans.require([r for r in recs if r["arm"] == "wp_all" and r["missing"] is None], "decoded wrong-period units")
    dec.save(out)
    _emit(recs, scores, out)


def _run_offset_crossing(cfg: DictConfig, out: Path, info: dict) -> None:
    e, src = cfg.study, Path(cfg.study.inputs.paired_offset_run)
    rows, sc = table.read(src / "rows.jsonl", "rows", COLUMNS), table.read(src / "scores.jsonl", "scores")
    yh_map = sc[(sc["kind"] == "decode") & (sc["candidate"] == "year")].set_index("row")["value"].to_dict()
    refs = rows[(rows["arm"] == "comparator") & rows["row"].isin(yh_map)].drop_duplicates(["form", "history", "time"])
    trends = {f: calibrate_linear(g["time"], g["row"].map(yh_map), min_rows=int(e.min_trend_rows))
              for f, g in refs.groupby("form")}
    wp = rows[(rows["arm"] == "wp_all") & rows["crossing_year"].notna() & rows["row"].isin(yh_map)]
    recs, scores = [], []
    for _, r in pd.concat([wp, refs]).iterrows():
        yh, t, is_wp = yh_map[r["row"]], float(r["time"]), r["arm"] == "wp_all"
        gap = int(r["crossing_year"] - t) if is_wp else None
        need = abs(gap) if is_wp else None
        _add_row(recs, scores, {**info, "unit": r["unit"], "subject": r["subject"], "history": r["history"],
                                "form": r["form"], "time": int(t), "arm": "wp" if is_wp else "correct",
                                "role": "native" if is_wp else "reference", "relation": "wrong_period" if is_wp else "correct",
                                "w_distance": int(need) if need is not None else None,
                                "direction": (1 if gap > 0 else -1) if is_wp else None,
                                "need_bin": ("need=1" if need == 1 else "need>=2") if need is not None else None},
                 {"e": calibrated_offset(t, yh, trends.get(r["form"])) if yh is not None else None, "year": yh})
    _emit(recs, scores, out)


# ---------------- decoder_power ----------------

def _decoder_scan_cells(cfg, fr, out, forms):
    """Each scan-family/form cohort, with read-position means shared across all probes."""
    e, layers = cfg.study, fr.sites["band"]
    if forms["templates"] and e.inputs.template_run:
        scan = Path(e.inputs.template_run)
        rows = su.read_rows(scan / "captures-index.jsonl")
        for form in forms["templates"]:
            cell = []
            for r in rows:
                view = r["templates"].get(form, {})
                native = view.get("native", {})
                category = native.get("category")
                if category in ("correct", "wrong_period") and not native.get("collision"):
                    means = _template_means(scan, view, layers)
                    if means is not None:
                        cell.append(({**r, "category": category}, means))
            yield "templates", form, cell
    if e.inputs.year_scan_run:
        scan = Path(e.inputs.year_scan_run)
        rows = [r for r in su.read_rows(scan / "rows.jsonl") if r["arm"] == "native" and not r.get("missing")
                and r.get("relation") in ("correct", "wrong_period")]
        if rows:
            st = su.States(scan / "states")
            if not all(st.has(r["unit"]) for r in rows) or not set(layers) <= set(st.idx.get("layers", ())):
                st = _states(cfg, fr, [r["unit"] for r in rows], layers, out)
            yield "year_scan", forms["year_scan"], [(dict(state_id=r["unit"], history_id=r["history"],
                   subject_id=r["subject"], year=r["time"], fold=fr.fold[r["subject"]], inner=fr.inner[r["subject"]],
                   category=r["relation"], gold=(r.get("labels") or {}).get("gold"), T_w=r.get("time_w")),
                   _means(st, r["unit"], layers)) for r in rows if st.has(r["unit"])]


def _run_decoder_power(cfg: DictConfig, out: Path, info: dict) -> None:
    from src.methods.year_probes import nested_years

    e = cfg.study
    fr = su.FramesRun(e.inputs.frames_run)
    layers, recs, scores = fr.sites["band"], [], []
    domain = np.arange(e.years[0], e.years[1] + 1)
    for source, form, cell in _decoder_scan_cells(cfg, fr, out, e.forms):
        by_fold = defaultdict(list)
        for r, means in cell:
            fold = r["fold"]
            band = frame_features(means, fr.bases("band", 1 - fold), layers)
            raw = raw_band_features(means, layers)
            if raw is not None and band is not None:
                by_fold[fold].append((r, {"frame": band, "raw": raw}))
        panel = [r for a in by_fold.values() for r, _ in a]
        preds = defaultdict(dict)
        for items in by_fold.values():
            rows = [r for r, _ in items]
            for input_ in dict.fromkeys(e.decoders.values()):
                methods = [m for m, k in e.decoders.items() if k == input_]
                x = np.asarray([v[input_] for _, v in items])
                y = nested_years(x, [r["year"] for r in rows], [r["inner"] for r in rows],
                                      [r["subject_id"] for r in rows],
                                      [r["category"] == "correct" and bool(r["gold"]) for r in rows],
                                      methods, e.grids, domain)
                for method, v in y.items():
                    preds[method].update({r["state_id"]: p for r, p in zip(rows, v) if np.isfinite(p)})
        common = set.intersection(*(set(preds[m]) for m in e.decoders))
        shared = [r for r in panel if r["state_id"] in common]
        report = plans.first_subjects(shared, e.limit)
        for method in e.decoders:
            y = preds[method]
            train = [r for r in shared if r["category"] == "correct" and r["gold"]]
            cal = calibrate_linear([r["year"] for r in train], [y[r["state_id"]] for r in train], min_rows=2)
            for r in report:
                sid, t = r["state_id"], r["year"]
                tw = r.get("T_w")
                direction = None if tw is None or t == tw else (1 if tw > t else -1)
                _add_row(recs, scores, {**info, "unit": sid, "subject": r["subject_id"], "history": r["history_id"],
                                       "fold": r["fold"], "form": form, "source": source, "arm": method,
                                       "role": "native", "relation": r["category"], "time": t, "time_w": tw,
                                       "direction": direction, "labels": {"gold": r["gold"]} if r["gold"] else {}},
                         {"year": y[sid], "o_tilde": calibrated_offset(t, y[sid], cal)})
    _emit(recs, scores, out)


# ---------------- cue_geometry ----------------

WHERE["native_common"] = lambda rows: rows["common_panel"].eq(True)
WHERE["native_resolved"] = lambda rows: rows["identity"].notna()


@outcome
def latest_holder_hit(rows, scores):
    """Latest-holder membership among all observed answers, including observed nonanswers."""
    target = rows["latest_ids"]
    hits = [float(q in ids) if ids else np.nan for q, ids in zip(rows["identity"], target)]
    return pd.Series(hits, index=rows.index)


def TRANSFORM(rows, scores, cfg):
    """Bind reference identities and the common-form cohort by history, not by subject alone."""
    if cfg.study.get("mode") != "cue_geometry" or not cfg.study.get("native"):
        return rows, scores
    take = rows["context"].eq("native")
    if take.any():
        forms = list(cfg.study.native.common)
        idx = ["model", "subject", "history"]
        native = rows.loc[take]
        bank = native.pivot(index=idx, columns="form", values="identity")
        n = native[native["form"].isin(forms)].groupby(idx)["form"].nunique()
        keys = pd.MultiIndex.from_frame(native[idx])
        rows.loc[take, "common_panel"] = keys.isin(n[n.eq(len(forms))].index)
        answer = bank.reindex(index=keys, columns=forms).astype(object)
        answer = answer.where(answer.notna(), None).to_dict("records")
        rows.loc[take, "labels"] = pd.Series(answer, index=native.index)
    return rows, scores


def _dated_region(entries, keys, region) -> dict:
    """Rotate held-out subject groups. With two groups the evaluated half supplies its own dated radius."""
    n = int(region.folds)
    subjects = {entries[k]["subject_id"] for k in keys}
    partition_seed = region.get("partition_seed")
    ranks = {s: seeded_key(json.dumps([partition_seed, s], separators=(",", ":"))) if partition_seed is not None else s
             for s in subjects}
    folds = su.k_folds(ranks.values(), None, n)
    group = {s: folds[r] for s, r in ranks.items()}
    dated = [k for k in keys if entries[k]["form"] == "digit"]
    g = lambda k: group[entries[k]["subject_id"]]
    out = {}
    for turn in range(n):
        fit = [k for k in dated if g(k) == turn]
        cal = [k for k in dated if g(k) == (turn + 1) % n]
        ev = [k for k in keys if g(k) == (turn + n - 1) % n]
        if len(fit) >= region.min_fit and len(cal) >= region.min_cal and ev:
            X = lambda ks: np.array([entries[k]["x"] for k in ks], float)
            md, inr, near = mahalanobis_region(X(fit), X(cal), X(ev))
            out.update({k: {"mahalanobis": float(m), "in_region": float(i), "nearest_dated": float(d)}
                        for k, m, i, d in zip(ev, md, inr, near)})
    return out


def _capture_cues(cfg, fr, out, forms, selections, correct, digit_ids, answer_format):
    """Dated decoder fit and held-out questions, rendered with the same answer format."""
    from src.data.prompts import form_text
    from src.interventions import prompt_positions

    e = cfg.study
    model, layers, fold = fr.model, fr.sites["band"], fr.fold
    q = fr.questions if answer_format == fr.questions.answer.name else su.Questions(
        model, fr.materials, name_caches=fr.caches, answer_format=answer_format)
    if q is fr.questions:
        states = _states(cfg, fr, correct, layers, out)
    else:
        states = su.States.capture(model, q, correct, layers, out / "states" / answer_format, batch=e.batch)
    bases = {f: fr.bases("band", f) for f in (0, 1)}
    decoders = {f: _ridge([(x, q.rows[s]["year"], q.rows[s]["subject_id"]) for s in correct
                           if states.has(s) and fold[q.rows[s]["subject_id"]] == f
                           and (x := frame_features(_means(states, s, layers), bases[f], layers)) is not None])
                for f in (0, 1)}
    digit, cues, prompts, reference = {}, {}, {}, {}
    for sid in digit_ids:
        r = q.rows[sid]
        f = fold[r["subject_id"]]
        if states.has(sid) and (x := frame_features(_means(states, sid, layers), bases[1 - f], layers)) is not None:
            h = r["history_id"]
            digit[sid] = {"subject_id": r["subject_id"], "history_id": h, "fold": f, "form": "digit",
                          "year": int(r["year"]), "x": x}
            reference.setdefault(h, r)
    for h, row in sorted(reference.items()):
        subject = row["subject_id"]
        f = fold[subject]
        for name in sorted(set().union(*selections.values())):
            text, literals = form_text(row, forms[name])
            p = prompt_positions(model, "P1" if literals.get("Y") else "Pn", q.answer.question(text), literals)
            ids = prompts[h, name] = list(p.input_ids)
            x = frame_features(_read_means(model, ids, su.read_positions(p), layers), bases[1 - f], layers)
            if x is not None:
                cues[f"{name}:{h}"] = {"subject_id": subject, "history_id": h, "fold": f, "form": name,
                                       "year": None, "x": x}
    return decoders, digit, cues, prompts


def _run_cue_geometry(cfg: DictConfig, out: Path, info: dict) -> None:
    from src.core.answer import Reader
    from src.data.history import read_support
    from src.data.prompts import annual_question, form_text, load_templates
    from src.models import load_model
    from src.studies.answers import read_annual
    from src.studies.time_frame_forms import histories, wording_probe_subjects

    e = cfg.study
    model = load_model(cfg.model)
    fr = su.FramesRun(e.inputs.frames_run, model)
    q = fr.questions
    correct = [r.id for r in su.correct_states(fr) if r.id in q.rows]
    hs = histories(fr)
    subjects = {h: q.rows[next(iter(ys.values()))[0]]["subject_id"] for h, ys in hs.items()}
    probe = wording_probe_subjects(hs, subjects, e.probe_subjects, e.probe_seed)
    chosen = plans.first_subjects(list(q.rows.values()), e.limit)
    by_h = defaultdict(dict)
    for r in chosen:
        by_h[r["history_id"]][int(r["year"])] = r["state_id"]
    digit_ids = [sid for h, ys in hs.items() if h in by_h and subjects[h] not in probe for sid, _ in ys.values()]
    cues = load_templates(e.forms_config)
    forms = cues["forms"]
    selections = {panel: set(spec.get("forms") or ((forms.keys() - set(cues["bare"])) | set(cues["controls"])))
                  for panel, spec in e.panels.items()}
    formats = {p: spec.get("answer_format", "default") for p, spec in e.panels.items()}
    recs, scores, prompts = [], [], {}
    for answer_format in sorted(set(formats.values())):
        take = {p: selections[p] for p in selections if formats[p] == answer_format}
        decoders, digit, captures, rendered = _capture_cues(cfg, fr, out, forms, take, correct, digit_ids, answer_format)
        if answer_format == q.answer.name:
            prompts.update(rendered)
        for panel, selected in take.items():
            entries = {**digit, **{k: row for k, row in captures.items() if row["form"] in selected}}
            geom = {}
            for route in (0, 1):
                keys = [k for k, v in entries.items() if 1 - v["fold"] == route]
                geom.update(_dated_region(entries, keys, e.panels[panel].region))
            for k, v in entries.items():
                form, h, f = v["form"], v["history_id"], v["fold"]
                ago, m = forms.get(form, {}).get("ago"), decoders.get(1 - f)
                _add_row(recs, scores, {**info, "unit": k if form == "digit" else h, "subject": v["subject_id"],
                                        "history": h, "fold": f, "form": form, "arm": form, "role": "native",
                                        "context": panel, "time": v["year"], "ago_n": float(ago) if ago else None},
                         {"year": float(m.predict(v["x"])[0]) if m is not None else None, **geom.get(k, {})})
    _emit(recs, scores, out)
    native = e.get("native")
    if not native:
        return
    support = read_support(e.inputs.support)
    templates = load_templates()
    units = []
    for h, years in sorted(by_h.items()):
        if h not in support:
            continue
        sid, hist = years[min(years)], support[h]
        latest = next((ids for y in sorted(hist.years, reverse=True)
                       if (ids := hist.applicability(y, native.tier)["applicable_ids"])), None)
        targets = {name: None for name in native.all_histories}
        if h in hs:
            targets.update(dict.fromkeys(native.surface_histories))
        targets.update({name: y for name, y in native.reference_years.items() if y in years})
        for name, y in targets.items():
            state = years[y] if y is not None else sid
            ids = q.ids(state) if y is not None else prompts.get((h, name))
            if ids is None:
                row = q.rows[state]
                if name == "Pn":
                    text = annual_question(templates, "Pn", row)
                else:
                    # The cue study used the same person-role wording for every relation.
                    person = templates["person"]["P1"].format(year=row["year"], role=row["role"].replace("-", " "),
                                                            subject=row["subject_surface"])
                    text, _ = form_text({**row, "text": person}, forms[name])
                ids = list(model.tokenize(q.answer.question(text)).input_ids)
            on_probe = h in hs and subjects[h] in probe and name in native.surface_histories
            units.append(Unit(f"native|{h}", hist.subject_id, ids,
                              columns={"history": h, "form": name, "context": "native", "time": y, "latest_ids": latest},
                              data={"sid": state, "max_new": int(native.probe_max_new if on_probe else native.max_new)}))

    reader = Reader(q.dictionary, q.resolver)
    def read(u, tokens, done):
        h, y = u.columns["history"], u.columns["time"]
        hist = support[h]
        missing = "mode violation" if set(tokens) & set(model.forbidden_generated_ids) else None
        answer = read_annual(model.answer_text(tokens), done, missing, None, row=q.rows[u.data["sid"]], reader=reader,
                             history=hist, app=hist.applicability(y, native.tier) if y is not None else None,
                             fmt=q.answer.name, taxonomy=None, planning=None)
        return {k: v for k, v in answer.items() if k not in ("category", "tier")} | {"missing": missing}

    run_study(model, Study(e.name, lambda: units, lambda u: [replace(NATIVE, name=u.columns["form"])], read, COLUMNS,
                           {"native": False, "batch": e.batch}), out, info)


# ---------------- purity ----------------

def _run_purity(cfg: DictConfig, out: Path, info: dict) -> None:
    e = cfg.study
    fr = su.FramesRun(e.inputs.frames_run)
    l, t = fr.sites["star"][0], fr.known.table
    states = {r.id: {"subject_id": r.subject, "history_id": r.history, "property_pid": r.relation_pid, "year": int(r.time),
                     "fold": fr.fold[r.subject]} for r in t[(t["relation"] == "asked") & t["holder"].notna()].itertuples()}
    sids = sorted(states)[:max(10, int(e.limit) * 10) if e.get("limit") else None]
    st = _states(cfg, fr, sids, [l], out)
    sids = [s for s in sids if st.has(s)]
    recs, scores = [], []
    for arm in ["BDAS"] + [f"rand-s{s}" for s in e.random_seeds] if sids else []:
        for f in (0, 1):
            ss, bases = [s for s in sids if states[s]["fold"] == f], fr.bases("star", 1 - f)
            if len(ss) < 5 or bases is None or l not in bases:
                continue
            M = bases[l].numpy() if arm == "BDAS" else random_basis(st.get(l, sids[0]).shape[-1], len(bases[l]),
                                                            int(arm.rsplit("s", 1)[1]), l).numpy()
            X = np.stack([st.get(l, s).mean(0).numpy().astype(np.float64) @ M.T for s in ss])
            groups = [seeded_int("dec-subject", states[s]["subject_id"], digits=8) % 5 for s in ss]
            probe = lambda key, cont: fit_probe(X, [states[s][key] for s in ss], groups, continuous=cont, lam=float(e.lam))[0]
            for s, y, rp, sp in zip(ss, probe("year", True), probe("property_pid", False), probe("subject_id", False)):
                r = states[s]
                _add_row(recs, scores, {**info, "unit": s, "subject": r["subject_id"], "history": r["history_id"],
                                        "fold": f, "form": e.form, "arm": arm, "role": "native", "op": "probe",
                                        "layer": str(l), "time": r["year"], "property": r["property_pid"],
                                        "decoder": "ridge_probe"},
                         {"year": float(y) if np.isfinite(y) else None,
                          "relation_hit": float(rp == r["property_pid"]) if rp is not None else None,
                          "subject_hit": float(sp == r["subject_id"]) if sp is not None else None}, layer=int(l))
    _emit(recs, scores, out)


# ---------------- controlled_wp ----------------

def _line(pts, part):
    """Slope (part 0) or intercept (part 1) of a line through >= 3 points with distinct x."""
    x, y = np.array([p[0] for p in pts], float), np.array([p[1] for p in pts], float)
    return float(np.polyfit(x, y, 1)[part]) if len(pts) >= 3 and np.ptp(x) > 0 else None


def _r2(pts) -> float | None:
    y, yh = np.array([p[0] for p in pts], float), np.array([p[1] for p in pts], float)
    sst = float(np.sum((y - y.mean()) ** 2)) if len(pts) >= 3 else 0.0
    return 1.0 - float(np.sum((yh - y) ** 2)) / sst if sst > 0 else None


def controlled_rows(block: int, b: dict, info: dict, site: str, read_layer: int, recs: list, scores: list) -> None:
    """Rows of one block of the controlled wrong-period readout."""
    for skey, decs in (b.get("validity") or {}).items():
        check_site, lay = skey.split("@L")
        for dec_name, m in decs.items():
            _add_row(recs, scores, {**info, "unit": f"b{block}:{skey}:{dec_name}", "subject": f"b{block}",
                                    "block": block, "form": "valid_time", "arm": dec_name, "role": "native",
                                    "op": "controlled_validity", "site": check_site, "layer": lay, "decoder": "pca_group"},
                     {"validity_r2": m.get("r2"), "calibration_slope": m.get("slope")}, layer=int(lay))
    for arm, a in (b.get("arms") or {}).items():
        if not a:
            continue
        seg, slope = a.get("answered_holder_segments") or {}, a.get("year_site_slope") or {}
        for dec_name in dict.fromkeys(("D_acq", "D_wh", a["decoder"])):
            vals = {"handover_jump": (seg.get(dec_name) or {}).get("handover_jump")}
            if dec_name == a["decoder"]:
                vals["shift_itt"] = a.get("itt")
            if dec_name == "D_acq":
                vals |= {"year_site_slope_diff": slope.get("slope_arm_minus_acquisition"),
                         "write_transfer_slope": a.get("write_transfer_slope")}
            _add_row(recs, scores, {**info, "unit": f"b{block}:{arm}:{dec_name}", "subject": f"b{block}",
                                    "block": block, "form": "valid_time", "arm": arm, "role": "native",
                                    "op": "controlled_read", "site": site, "layer": str(read_layer),
                                    "decoder": dec_name}, vals, layer=read_layer)

        for r, control, d in a["matched"]:
            _add_row(recs, scores, {**info, "unit": r["unit"], "subject": r["subject"], "block": block,
                                    "form": r["form"], "arm": arm, "role": "native", "op": "controlled_matched",
                                    "site": site, "layer": str(read_layer), "decoder": a["decoder"],
                                    "time": r["time"], "labels": r["labels"], "identity": r["identity"],
                                    "source_unit": control["unit"], "source_time": control["time"]},
                     {"shift_did_matched": d}, layer=read_layer)


def _decode_block(acq_rows, arm_rows, vecs, read, write_layer: int, pca_k: int, taps=None) -> dict:
    """Group-held-out PCA and OLS year maps with matched correct controls for generated takeovers."""
    read_site, read_layer = read["site"], int(read["layer"])
    subjects = sorted({r["subject"] for r in acq_rows})
    n_groups = max(1, min(4, len(subjects)))
    grp = su.k_folds(subjects, None, n_groups)
    gold = lambda r: (r.get("labels") or {}).get("gold")
    acq_correct = [r for r in acq_rows if gold(r) is not None and r.get("identity") == gold(r) and r.get("time") is not None]

    @cache
    def basis(site, layer, group):
        X = np.asarray([vecs["acquisition", r["unit"], site, layer] for r in acq_correct
                        if grp[r["subject"]] != group and ("acquisition", r["unit"], site, layer) in vecs], float)
        if len(X) < 2:
            return None
        mu = X.mean(0)
        k = min(pca_k, len(X) - 1, X.shape[1])
        try:
            V = np.linalg.svd(X - mu, full_matrices=False)[2][:k]
        except np.linalg.LinAlgError:
            from scipy.linalg import svd
            V = svd(X - mu, full_matrices=False, lapack_driver="gesvd")[2][:k]
        return mu, V

    def fit(site, layer, arm="acquisition", correct=acq_correct):
        out = {}
        for g in range(n_groups):
            fitted = basis(site, layer, g)
            if fitted is None:
                continue
            mu, V = fitted
            tr = [r for r in correct if grp[r["subject"]] != g and (arm, r["unit"], site, layer) in vecs]
            if len(V) and len(tr) >= MIN_FIT:
                X = np.asarray([vecs[arm, r["unit"], site, layer] for r in tr], float)
                Z, Y = (X - mu) @ V.T, [float(r["time"]) for r in tr]
                by_h = defaultdict(list)
                for r, z in zip(tr, Z):
                    by_h[(r["subject"], gold(r))].append(z)
                gm = {h: np.mean(zs, axis=0) for h, zs in by_h.items()}
                out[g] = {"mu": mu, "V": V, "means": gm, "acq": fit_affine(Z, Y, "ols"),
                          "wh": fit_affine([z - gm[(r["subject"], gold(r))] for r, z in zip(tr, Z)], Y, "ols")}
        return out

    def decode(arm, r, site, layer, decs, within=False, vector=None):
        d = decs.get(grp.get(r["subject"], 0))
        v = vecs.get((arm, r["unit"], site, layer)) if vector is None else vector
        if v is None or d is None:
            return None
        z = (v - d["mu"]) @ d["V"].T
        if not within:
            return float(d["acq"].predict(z)[0])
        gm = d["means"].get((r["subject"], gold(r)))
        return float(d["wh"].predict(z - (gm if gm is not None else np.mean(list(d["means"].values()), axis=0)))[0])

    sites = {(read_site, read_layer), ("C", int(read.get("calibration_layer", read_layer))), ("Y", write_layer)}
    decs = {(site, layer): fit(site, layer) for site, layer in sorted(sites)}

    def pts(arm, rows, key, within=False, maps=None):
        return [(float(r["time"]), y) for r in rows
                if r.get("time") is not None and (y := decode(arm, r, *key, decs[key] if maps is None else maps, within)) is not None]

    def validity_of(points):
        return {"r2": _r2(points), "slope": _line(points, 0)}

    validity = {f"{s}@L{l}": {name: validity_of(pts("acquisition", acq_correct, (s, l), within))
                              for name, within in (("D_acq", False), ("D_wh", True))} for s, l in sorted(sites)}
    read_key, cal_key = (read_site, read_layer), ("C", int(read.get("calibration_layer", read_layer)))
    acq_by_u, handover = {r["unit"]: r for r in acq_rows}, {}
    for s in subjects:
        ys = {p: [float(r["time"]) for r in acq_rows if r["subject"] == s and r.get("period") == p and r.get("time") is not None]
              for p in (0, 1)}
        if ys[0] and ys[1]:
            handover[s] = (max(ys[0]) + min(ys[1])) / 2.0
    arms_out = {}
    for arm, rs in arm_rows.items():
        if not rs:
            continue
        forward = arm in ("NL", "OL+RB")
        period, orient = (0, 1.0) if forward else (1, -1.0)
        correct = [r for r in rs if gold(r) is not None and r.get("identity") == gold(r)]
        for site, layer in sorted(sites):
            validity[f"{site}@L{layer}"][f"D_acq_on_{arm}"] = validity_of(pts(arm, correct, (site, layer)))
        maps = fit(*read_key, arm, correct) if read["decoder"] == "D_arm" else decs[read_key]
        if read["decoder"] == "D_arm":
            validity[f"{read_site}@L{read_layer}"][f"D_arm_{arm}"] = validity_of(pts(arm, correct, read_key, maps=maps))
        every, ctrl = defaultdict(list), defaultdict(list)
        for r in rs:
            if r.get("period") != period or r["unit"] not in acq_by_u:
                continue
            ya = decode(arm, r, *read_key, maps)
            yb = decode("acquisition", acq_by_u[r["unit"]], *read_key, maps)
            if ya is not None and yb is not None:
                every[r["subject"]].append((r, orient * (ya - yb)))
                if r.get("identity") == gold(r):
                    ctrl[r["subject"]].append((r, orient * (ya - yb)))
        matched = []
        for s, items in every.items():
            h = handover.get(s)
            for r, d in items:
                if not (other := (r.get("labels") or {}).get("other")) or r.get("identity") != other:
                    continue
                others = [(cr, cd) for cr, cd in ctrl.get(s, []) if cr["unit"] != r["unit"]]
                if others:
                    best = min(others, key=lambda x: abs(abs(x[0]["time"] - h) - abs(r["time"] - h)) if h is not None
                               else abs(x[0]["time"] - r["time"]))
                    matched.append((r, best[0], d - best[1]))
        mean = lambda by: float(np.mean([np.mean(v) for v in by.values()])) if by else None
        holder = "B" if forward else "A"
        segments = {}
        for name, within in (("D_acq", False), ("D_wh", True)):
            side = {0: [], 1: []}
            for r in rs:
                if r.get("time") is None or r["subject"] not in handover or not (r.get("labels") or {}).get(holder) \
                        or r.get("identity") != r["labels"][holder]:
                    continue
                if (yh := decode(arm, r, *read_key, decs[read_key], within)) is not None:
                    h = handover[r["subject"]]
                    side[0 if r.get("period") == 0 else 1].append((float(r["time"]) - h, yh - h))
            ia, ib = _line(side[0], 1), _line(side[1], 1)
            segments[name] = {"handover_jump": ia - ib if ia is not None and ib is not None else None}
        sa = _line(pts(arm, rs, ("Y", write_layer)), 0)
        sb = _line(pts("acquisition", acq_rows, ("Y", write_layer)), 0)
        transfer = []
        for r in rs:
            if not (after := (taps or {}).get((arm, r["unit"]))):
                continue
            before = decode(arm, r, *cal_key, decs[cal_key])
            if before is not None:
                for shift, vector in after:
                    if (y := decode(arm, r, *cal_key, decs[cal_key], vector=vector)) is not None:
                        transfer.append((shift, y - before))
        arms_out[arm] = {"itt": mean({s: [d for _, d in v] for s, v in every.items()}), "matched": matched,
                         "decoder": read["decoder"], "answered_holder_segments": segments,
                         "write_transfer_slope": _line(transfer, 0),
                         "year_site_slope": {"slope_arm_minus_acquisition": sa - sb if sa is not None and sb is not None else None}}
    return {"validity": validity, "arms": arms_out}


def fit_order_write_frame(lm, block, prompts, queries, states, e, out):
    """Fit the acquisition year frame on the fit half's different-holder, same-subject pairs."""
    import hashlib
    import random

    from src.methods import das
    from src.studies.time_helpers import fit_and_save

    w, layer = e.writes, int(e.write_layer)
    fid = f"year-L{layer}-block{block}"
    cached, _ = das.load(out / "frames", fid)
    if cached is not None:
        return cached
    by = defaultdict(list)
    for key, q in queries.items():
        if q.columns.get("template") == w.template and ("acquisition", key) in states:
            by[q.unit].append(key)
    def split_key(subject):
        key = json.dumps([int(w.split_key), block, subject], separators=(",", ":"))
        return hashlib.sha256(key.encode()).hexdigest()

    train = sorted(by, key=split_key)[:len(by) // 2]
    examples, buckets = [], defaultdict(list)
    for subject, keys in by.items():
        if subject not in train:
            continue
        early, late = ([k for k in keys if queries[k].columns["period"] == period] for period in (0, 1))
        for a in early:
            for b in late:
                for key, donor in ((a, b), (b, a)):
                    p, conts, _, site = prompts[key]
                    z = states["acquisition", donor]
                    if len(z) == len(site["Y"]):
                        example = dict(prompt=p, cont=conts[queries[donor].labels["gold"]], positions=site["Y"],
                                       sources={layer: torch.from_numpy(z)})
                        examples.append(example)
                        buckets[len(z)].append(example)
    if not examples:
        return None
    batches = []
    for u in range(int(w.fit.updates)):
        rng = random.Random(int(w.fit.seed) + u)
        bucket = buckets[len(rng.choice(examples)["positions"])]
        batches.append([rng.choice(bucket) for _ in range(int(w.fit.batch))])
    fit_and_save(lm, out, fid, [layer], batches, lambda x: x, w.fit, seed=int(w.fit.seed),
                 examples=len(examples), subjects=train)
    return das.load(out / "frames", fid)[0]


def write_takeovers(lm, block, adapter, rows, prompts, states, basis, e, info, recs, scores):
    """Write the same query's acquisition state and a deep own-period donor into generated takeovers."""
    from src.core.answer.candidates import read_closed_answer
    from src.interventions import capture
    from src.methods.controls import matched
    from src.study.arms import interchange
    from src.study.runner import Study, Unit, unit_rows
    from src.studies.learning import ARMS

    w, layer = e.writes, int(e.write_layer)
    cs, acq, mid = w.controls, w.sources.acquisition, w.sources.in_tenure
    period = int(ARMS[adapter][-1] == "A")
    by, taps = defaultdict(list), {}
    for r in rows:
        if r.get("template") == w.template:
            by[r["subject"]].append(r)

    def read(u, tokens, done):
        text = lm.answer_text(tokens)
        identity = read_closed_answer(text, list(u.candidates), spacing_tolerant=True)["value"] if done else None
        return {"text": text, "identity": identity, "done": done}

    for subject, group in by.items():
        if not (a := [r["time"] for r in group if r["period"] == 0]) or not (b := [r["time"] for r in group if r["period"] == 1]):
            continue
        h = (max(a) + min(b)) / 2
        for r in group:
            if r["period"] != period or r.get("identity") is None or r["identity"] != r["labels"].get("other"):
                continue
            key, year = r["unit"], r["time"]
            ids, conts, prefix, sites = prompts[key]
            valid = [g for g in group if g["labels"]["gold"] == r["labels"]["gold"]]
            donor = max(valid, key=lambda g: abs(g["time"] - h))

            def treatment(name, source, d):
                z = states.get((source, d["unit"]))
                if z is None or len(z) != len(sites["Y"]):
                    return None
                return interchange(name, basis, {layer: torch.from_numpy(z)}, sites["Y"], source=source,
                                   source_unit=d["unit"], source_time=d["time"], layer=str(layer), site="Y")

            arms = []
            for name, source, d in ((acq, "acquisition", r), (mid, adapter, donor)):
                if a := treatment(name, source, d):
                    arms += [a, *(matched(a, kind, int(seed)) for kind, seed in cs.items())]
            if not arms:
                continue
            u = Unit(key, subject, ids, conts, r["labels"],
                     {"block": block, "adapter": adapter, "form": w.template, "time": year, "scenario": "controlled_write"})
            study = Study(e.name, lambda: [u], lambda u: arms, read, COLUMNS,
                          {"max_new": lm.new_tokens(int(w.max_new)), "batch": int(e.batch)})
            wrote, scored = unit_rows(lm, study, u, info)
            offset = len(recs)
            recs.extend(dict(row=offset + i, **v) for i, v in enumerate(wrote))
            scores.extend(dict(row=offset + v.pop("i"), **v) for v in scored)
            if not sites["C"] or not w.get("offsets"):
                continue
            others = [g for g in group if g["time"] != year]
            nearby = [min(others, key=lambda g: abs(g["time"] - year - shift)) for shift in w.offsets] if others else []
            grid = {d["unit"]: d for d in nearby}
            cached = {}
            for d in (donor, *grid.values()):
                if arm := treatment("calibration", adapter, d):
                    patches, _ = arm.build([], None)
                    if d["unit"] not in cached:
                        after = capture(lm, [ids + prefix], sites["C"][-1:], layers=[int(e.read.calibration_layer)],
                                        patches=[patches])
                        cached[d["unit"]] = after[0, 0, 0].cpu().numpy()
                    taps.setdefault((adapter, key), []).append((d["time"] - year, cached[d["unit"]]))
    return taps


def _run_controlled_wp(cfg: DictConfig, out: Path, info: dict) -> None:
    """Per-block year decoding on the adapters and evaluation rows of a learning/order run."""
    from src.interventions import capture
    from src.methods.lora import LoraRecipe, adapter_scan
    from src.models import load_model

    from src.scenarios.two_holder import order_world
    from src.studies.learning import order_queries
    from src.study.learning import training_config

    e, run = cfg.study, Path(cfg.study.inputs.learning_run)
    dated = [dict(r, unit=r["question"]) for r in su.read_rows(run / "rows.jsonl")
             if r.get("form") in ("record", "valid_time") and r.get("time") is not None]
    blocks = sorted({int(r["block"]) for r in dated if r.get("block") is not None and r["arm"] == "acquisition"})
    recs, scores = [], []
    if not blocks:
        return _emit(recs, scores, out)
    spec = training_config(run)
    lm = load_model(cfg.model)
    read_layer, write_layer = int(e.read.layer), int(e.write_layer)
    layers = sorted({read_layer, int(e.read.calibration_layer), write_layer})
    with adapter_scan(lm, LoraRecipe.from_config(spec.recipe), seed=int(spec.get("lora_init", 20261023))) as load:
        for block in blocks[:e.get("limit") or None]:
            by_arm = defaultdict(list)
            for r in dated:
                if int(r["block"]) == block:
                    by_arm[r["arm"]].append(r)
            queries = {q.id: q for q in order_queries(spec, order_world(lm, spec, block)) if q.columns.get("time") is not None}
            prompts = {qid: learned_prompt(lm, q) for qid, q in queries.items()}
            year_states, taps = {}, {}
            vecs = {}
            for arm in ("acquisition", "NL", "OL", "OL+RB"):
                ad = run / "adapters" / f"block{block}" / arm / "adapter.pt"
                if not by_arm[arm]:
                    continue
                load(ad)
                groups = defaultdict(list)
                for r in by_arm[arm]:
                    ids, _, prefix, sites = prompts[r["unit"]]
                    groups[len(ids) + len(prefix), len(sites["Y"]), bool(sites["C"])].append(r["unit"])
                for (_, n_year, n_prefix), keys in groups.items():
                    for i0 in range(0, len(keys), int(e.batch)):
                        part = keys[i0:i0 + int(e.batch)]
                        inputs = [prompts[k] for k in part]
                        states = capture(lm, [ids + prefix for ids, _, prefix, _ in inputs],
                                         [sites["Y"] + sites["C"][-1:] for _, _, _, sites in inputs],
                                         layers=layers).float().cpu().numpy()
                        for i, l in enumerate(layers):
                            for j, k in enumerate(part):
                                vecs[(arm, k, "Y", l)] = states[i, j, :n_year].mean(0)
                                if l == write_layer and e.get("writes"):
                                    year_states[(arm, k)] = states[i, j, :n_year].copy()
                                if n_prefix:
                                    vecs[(arm, k, "C", l)] = states[i, j, -1]
                if e.get("writes"):
                    if arm == "acquisition":
                        basis = fit_order_write_frame(lm, block, prompts, queries, year_states, e, out)
                    elif basis is not None:
                        got = write_takeovers(lm, block, arm, by_arm[arm], prompts, year_states, basis, e, info, recs, scores)
                        taps.update(got)
            res = _decode_block(by_arm["acquisition"], {k: by_arm[k] for k in ("NL", "OL", "OL+RB")}, vecs,
                                e.read, write_layer, int(e.pca_k), taps)
            controlled_rows(block, res, info, e.read.site, read_layer, recs, scores)
    _emit(recs, scores, out)


MODES = {"paired_offset": _run_paired_offset, "offset_crossing": _run_offset_crossing,
         "decoder_power": _run_decoder_power, "cue_geometry": _run_cue_geometry, "purity": _run_purity,
         "controlled_wp": _run_controlled_wp}


def run(cfg: DictConfig, out: Path) -> None:
    MODES[cfg.study.mode](cfg, out, run_info(cfg))


STAGES = {"run": run, "estimate": partial(estimate, module=sys.modules[__name__]), "fit_frame_year": fit_frame_year}
