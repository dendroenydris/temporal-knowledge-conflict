"""Decode time, other variables and cue geometry from captured model states."""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from functools import cache, lru_cache, partial
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from src.core import table
from src.core.answer.classify import tenure_direction
from src.core.known import LEGACY_CATEGORIES, saved_answer
from src.core.outcomes import column, compute, decoded, outcome
from src.core.stats import _interval, _resample, _slope_terms, boot, cell_rows, statistic
from src.methods.controls import random_basis
from src.methods.probing import (MIN_FIT, RoutedDecoder, calibrate_linear, calibrated_offset, fit_affine, fit_probe,
                                 frame_features, mahalanobis_region, raw_band_features, select_hyperparameter)
from src.studies.time_helpers import wrong_period_target
from src.study import plans, units as su
from src.study.runner import estimate, run_info
from src.utils.formats import read_json, sha256_file, write_json
from src.utils.hashing import seeded_int, seeded_key

COLUMNS = {"time_w": int, "direction": int, "w_distance": int, "need_bin": str,
           "ago_n": float, "decoder": str, "site": str, "target": str, "property": str}

# cue_geometry forms: (auxiliary, suffix, years ago)
CUE_INSTRUCTION = " Reply with only the person's full name."
CUES = {
    "has-been": ("has been", "", None), "will-be": ("will be", "", None), "had-been": ("had been", "", None),
    "is-serving": ("is serving as", "", None), "used-to": ("used to be", "", None), "now": ("is", " now", None),
    "recently": ("was recently", "", None), "formerly": ("was formerly", "", None),
    "ago-1": ("was", " one year ago", 1.0), "ago-5": ("was", " five years ago", 5.0),
    "ago-10": ("was", " ten years ago", 10.0), "next-year": ("will be", " next year", None),
    "march-2015": ("was", " in March 2015", None), "decade": ("was", " in the 2010s", None),
    "interval": ("was", " between 2010 and 2012", None), "before": ("was", " before 2010", None),
    "after": ("was", " after 2010", None), "D15": ("was", " in 2015", None), "D10": ("was", " in 2010", None),
}
BARE_FORMS = {"present-bare": ("is", ""), "Pn": ("was", ""), "currently": ("is currently", ""),
              "this-year": ("is", " this year"), "last-year": ("was", " last year")}


# ---------------- outcomes and statistics ----------------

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
    return point, *_interval(est[1:]), ns, nr, len(used) - nr, []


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
    """Planning rows as pair-selection records."""
    out = []
    for r in rows:
        form = {"year_first": "P0", "year_last": "P1"}.get(r.get("form"), r.get("form"))
        if form not in ("P0", "P1") or r.get("time") is None:
            continue
        out.append({"prompt_id": r["unit"], "state_id": r.get("state") or r["unit"].rsplit(":", 1)[0],
                    "subject_id": r["subject"], "history_id": r["history"], "template_id": form, "year": int(r["time"]),
                    **{k: v for k, v in saved_answer(r).items() if k in ("presentation_class", "G", "endorsed_ids")},
                    "distance_bin": _distance_bin(r.get("handover_distance"))})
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


def _scan_captures(scan, fr, layers, forms):
    """Correct native rows and features from the template scan."""
    rows = su.read_rows(scan / "captures-index.jsonl")

    def vector(r, form, fold):
        view, bases = r["templates"].get(form), fr.bases("band", fold)
        p = scan / view["captures"]["file"] if view and view.get("captures", {}).get("file") else None
        if bases is None or p is None or not p.exists():
            return None
        with np.load(p) as z:
            if any(f"native|L{l}" not in z.files or l not in bases for l in layers):
                return None
            return np.concatenate([z[f"native|L{l}"].astype(np.float64) @ np.asarray(bases[l], np.float64).T for l in layers])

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
    known = _known_rows(su.read_rows(e.inputs.known))
    pairs, captures = _select_pairs(known, read_support(e.inputs.support))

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

    if e.inputs.template_run is None:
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
    if e.inputs.template_run is None:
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
                emit(pair["wp_id"], "wp_all", wp, *live(pair["wp_id"]), relation="wrong_period", **fields)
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
    trends = {}
    for form, g in rows[rows["arm"] == "pool"].groupby("form"):
        pts = [(float(t), yh_map[i]) for i, t in zip(g["row"], g["time"]) if i in yh_map and t is not None]
        trends[form] = calibrate_linear([p[0] for p in pts], [p[1] for p in pts], min_rows=int(e.min_trend_rows))
    recs, scores = [], []
    for _, r in rows[rows["arm"].isin(["wp_all", "pool"])].iterrows():
        if r["time"] is None:
            continue
        yh, t, is_wp = yh_map.get(r["row"]), float(r["time"]), r["arm"] == "wp_all"
        need = r["w_distance"] if is_wp else None
        _add_row(recs, scores, {**info, "unit": r["unit"], "subject": r["subject"], "history": r["history"],
                                "form": r["form"], "time": int(t), "arm": "wp" if is_wp else "correct",
                                "role": "native" if is_wp else "reference", "relation": "wrong_period" if is_wp else "correct",
                                "w_distance": int(need) if need is not None else None,
                                "direction": int(r["direction"]) if is_wp and r["direction"] is not None else None,
                                "need_bin": ("need=1" if need == 1 else "need>=2") if need is not None else None},
                 {"e": calibrated_offset(t, yh, trends.get(r["form"])) if yh is not None else None, "year": yh})
    _emit(recs, scores, out)


# ---------------- decoder_power ----------------

def _decoder_eval_rows(states, correct, wp, limit):
    """Choose reserved subjects with enough correct training rows in their outer fold."""
    outer = Counter(r["fold"] for r in correct)
    inner = Counter((r["fold"], r["inner"]) for r in correct)
    eligible = [r for r in states if (r["relation"] == "asked" and r["gold_id"] or r["state_id"] in wp)
                and outer[r["fold"]] - inner[r["fold"], r["inner"]] >= MIN_FIT]
    wrong = {r["subject_id"] for r in eligible if r["state_id"] in wp}
    selected = set(sorted({r["subject_id"] for r in eligible}, key=lambda s: (s not in wrong, s))[:limit])
    return [r for r in eligible if r["subject_id"] in selected]


def _run_decoder_power(cfg: DictConfig, out: Path, info: dict) -> None:
    e = cfg.study
    fr = su.FramesRun(e.inputs.frames_run)
    layers, t, fold = fr.sites["band"], fr.known.table, fr.fold
    gold = {h: dict(zip(g["time"].astype(int), g["holder"])) for h, g in t.groupby("history")}
    correct = t[(t["relation"] == "asked") & t["holder"].notna()]
    known = {h: dict(zip(g["time"].astype(int), g["holder"])) for h, g in correct.groupby("history")}
    states, wp = [], {}
    for r in t.itertuples():
        states.append({"state_id": r.id, "subject_id": r.subject, "history_id": r.history, "year": int(r.time),
                       "fold": fold[r.subject], "inner": fr.inner[r.subject], "gold_id": r.holder, "relation": r.relation})
        if r.relation == "other_holder" and r.answer and r.holder:
            wp[r.id] = wrong_period_target(gold[r.history], known.get(r.history, {}), int(r.time), r.holder, r.answer)
    limited = e.get("limit")
    if limited:
        correct = [r for r in states if r["relation"] == "asked" and r["gold_id"]]
        held_out = _decoder_eval_rows(states, correct, {s for s, w in wp.items() if w["T_w"] is not None}, int(limited))
        if not held_out:
            return _emit([], [], out)
        eval_ids = {r["state_id"] for r in held_out}
        active_folds = {r["fold"] for r in held_out}
        fit_ids = eval_ids | {r["state_id"] for r in correct if r["fold"] in active_folds}
        states = [r for r in states if r["state_id"] in fit_ids]
    st = _states(cfg, fr, [r["state_id"] for r in states], layers, out)
    states = [r for r in states if st.has(r["state_id"])]
    raw = {r["state_id"]: _means(st, r["state_id"], layers) for r in states}
    correct = [r for r in states if r["relation"] == "asked" and r.get("gold_id")]
    pool = lambda items: (np.asarray([x for _, x in items], float), np.asarray([r["year"] for r, _ in items], float),
                          [r["subject_id"] for r, _ in items])
    recs, scores = [], []
    for name in list(e.decoders):
        method = {"ridge_frame": "ridge", "pca_raw": "pca", "direction_raw": "pls"}[name]
        feat = (lambda r: frame_features(raw[r["state_id"]], fr.bases("band", 1 - r["fold"]), layers)) if method == "ridge" \
            else (lambda r: raw_band_features(raw[r["state_id"]], layers))
        by_fold = defaultdict(list)
        for r in correct:
            if (x := feat(r)) is not None:
                by_fold[r["fold"]].append((r, x))
        hp_all = None
        if method != "ridge":
            inner_l = [[r["inner"] for r, _ in v] for v in by_fold.values()]
            cell = min((len(v) - v.count(i) for v in inner_l for i in set(v)), default=0)
            pooled = [it for v in by_fold.values() for it in v]
            if len(pooled) >= MIN_FIT and cell > 2:
                hp_all = select_hyperparameter(*pool(pooled), method, max_k=cell - 2)[0]
        preds = {}
        for f, items in by_fold.items():
            hp = select_hyperparameter(*pool(items), method)[0] if method == "ridge" and len(items) >= MIN_FIT else hp_all
            if len(items) < MIN_FIT or hp is None:
                continue
            inner_folds = {r["inner"] for r, _ in items}
            if limited:
                inner_folds.update(r["inner"] for r in held_out if r["fold"] == f)
            for inn in sorted(inner_folds):
                tr = [(r, x) for r, x in items if r["inner"] != inn]
                dec = fit_affine(*pool(tr)[:2], method, **hp) if len(tr) >= MIN_FIT else None
                for r in (rr for rr in states if dec is not None and rr["fold"] == f and rr["inner"] == inn):
                    if (x := feat(r)) is not None:
                        preds[r["state_id"]] = float(dec.predict(x)[0])
        c_pts = [(float(r["year"]), preds[r["state_id"]]) for r in correct if r["state_id"] in preds]
        cal = calibrate_linear([p[0] for p in c_pts], [p[1] for p in c_pts])
        for r in (r for r in states if r["state_id"] in preds and (not limited or r["state_id"] in eval_ids)):
            yh, w = preds[r["state_id"]], wp.get(r["state_id"]) or {}
            tw = w.get("T_w")
            _add_row(recs, scores, {**info, "unit": r["state_id"], "subject": r["subject_id"], "history": r["history_id"],
                                    "fold": r["fold"], "form": e.form, "source": "year_scan", "arm": name, "role": "native",
                                    "relation": LEGACY_CATEGORIES.get(r["relation"], r["relation"]),
                                    "stratum": w.get("stratum"), "time": r["year"], "time_w": tw,
                                    "direction": (1 if tw > r["year"] else -1) if tw is not None and tw != r["year"] else None,
                                    "decoder": name},
                     {"year": yh, "o_tilde": calibrated_offset(float(r["year"]), yh, cal)})
    _emit(recs, scores, out)


# ---------------- cue_geometry ----------------

def _bare_geometry(entries, keys) -> dict:
    """Per subject half: Mahalanobis distance to the other half's dated states and the nearest dated distance."""
    half = su.k_folds((entries[k]["subject_id"] for k in keys), None, 2)
    out = {}
    for h in (0, 1):
        ref = [entries[k]["x"] for k in keys if entries[k]["form"] == "digit" and half[entries[k]["subject_id"]] != h]
        own = [k for k in keys if half[entries[k]["subject_id"]] == h]
        if len(ref) > 3 and own:
            md, _, near = mahalanobis_region(np.array(ref), np.array(ref), np.array([entries[k]["x"] for k in own]))
            out.update({k: {"mahalanobis": float(m), "nearest_dated": float(n)} for k, m, n in zip(own, md, near)})
    return out


def _cue_region(entries, keys, seed_key) -> dict:
    """Three subject groups in turn: fit on one group's dated states, the 95 % radius on the next's, evaluated on the
    third's states."""
    group = su.k_folds((entries[k]["subject_id"] for k in keys), seed_key, 3, tag=None)
    g = lambda k: group[entries[k]["subject_id"]]
    out = {}
    for turn in range(3):
        fit = [k for k in keys if entries[k]["form"] == "digit" and g(k) == turn]
        cal = [k for k in keys if entries[k]["form"] == "digit" and g(k) == (turn + 1) % 3]
        ev = [k for k in keys if g(k) == (turn + 2) % 3]
        if len(fit) >= 2 and cal and ev:
            X = lambda ks: np.array([entries[k]["x"] for k in ks], float)
            md, inr, near = mahalanobis_region(X(fit), X(cal), X(ev))
            out.update({k: {"mahalanobis": float(m), "in_region": float(i), "nearest_dated": float(n)}
                        for k, m, i, n in zip(ev, md, inr, near)})
    return out


def _run_cue_geometry(cfg: DictConfig, out: Path, info: dict) -> None:
    from src.models import load_model

    e = cfg.study
    model = load_model(cfg.model)
    fr = su.FramesRun(e.inputs.frames_run, model)
    layers, t, fold, q = fr.sites["band"], fr.known.table, fr.fold, fr.questions
    scope = set(t["id"])
    sched = [r for sid, r in q.rows.items() if sid in scope]
    correct = [r.id for r in t[(t["relation"] == "asked") & t["holder"].notna()].itertuples() if r.id in q.rows]
    if e.get("limit"):
        fold_size = Counter(fold[q.rows[s]["subject_id"]] for s in correct)
        eligible = {q.rows[s]["subject_id"] for s in correct
                    if fold_size[1 - fold[q.rows[s]["subject_id"]]] >= MIN_FIT}
        sched = plans.first_subjects([r for r in sched if r["subject_id"] in eligible] or sched, e.limit)
    by_h = {}
    for r in sched:
        by_h.setdefault(r["history_id"], r)
    st = _states(cfg, fr, sorted(set(correct) | {r["state_id"] for r in sched}), layers, out)
    decoders = {f: _ridge([(x, q.rows[s]["year"], q.rows[s]["subject_id"]) for s in correct
                           if st.has(s) and fold[q.rows[s]["subject_id"]] == f
                           and (x := frame_features(_means(st, s, layers), fr.bases("band", f), layers)) is not None])
                for f in (0, 1)}
    digit = {}
    for r in sched:
        f = fold[r["subject_id"]]
        if st.has(r["state_id"]) and (x := frame_features(_means(st, r["state_id"], layers), fr.bases("band", 1 - f), layers)) is not None:
            digit[r["state_id"]] = {"subject_id": r["subject_id"], "history_id": r["history_id"], "fold": f,
                                    "form": "digit", "year": int(r["year"]), "x": x}
    recs, scores = [], []
    for panel, forms in (("bare", BARE_FORMS), ("cues", CUES)):
        entries = dict(digit)
        for h, r in sorted(by_h.items()):
            f, role = fold[r["subject_id"]], (r.get("role") or "holder").replace("-", " ")
            for name, (aux, suffix, *_) in forms.items():
                ids = list(model.tokenize(f"Who {aux} the {role} of {r.get('subject_surface') or r['subject_id']}{suffix}?"
                                          + CUE_INSTRUCTION).input_ids)
                x = frame_features(_read_means(model, ids, list(range(max(0, len(ids) - 4), len(ids))), layers),
                                   fr.bases("band", 1 - f), layers)
                if x is not None:
                    entries[f"{name}:{h}"] = {"subject_id": r["subject_id"], "history_id": h, "fold": f, "form": name,
                                              "year": None, "x": x}
        geom = {}
        for route in (0, 1):
            keys = [k for k, v in entries.items() if 1 - v["fold"] == route]
            geom.update(_cue_region(entries, keys, e.region_seed) if panel == "cues" else _bare_geometry(entries, keys))
        for k, v in entries.items():
            ago, g, m = CUES.get(v["form"], (None,) * 3)[2], geom.get(k, {}), decoders.get(1 - v["fold"])
            _add_row(recs, scores, {**info, "unit": k if v["form"] == "digit" else v["history_id"], "subject": v["subject_id"],
                                    "history": v["history_id"], "fold": v["fold"], "form": v["form"], "arm": v["form"],
                                    "role": "native", "context": panel, "time": v["year"], "ago_n": float(ago) if ago else None},
                     {"year": float(m.predict(v["x"])[0]) if m is not None else None,
                      **{x: g.get(x) for x in ("mahalanobis", "in_region", "nearest_dated")}})
    _emit(recs, scores, out)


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


def controlled_rows(block: int, b: dict, info: dict, read_layer: int, recs: list, scores: list) -> None:
    """Rows of one block of the controlled wrong-period readout."""
    for skey, decs in (b.get("validity") or {}).items():
        site, lay = skey.split("@L")
        for dec_name, m in decs.items():
            _add_row(recs, scores, {**info, "unit": f"b{block}:{skey}:{dec_name}", "subject": f"b{block}",
                                    "block": block, "form": "valid_time", "arm": dec_name, "role": "native",
                                    "op": "controlled_validity", "site": site, "layer": lay, "decoder": "pca_group"},
                     {"validity_r2": (m or {}).get("r2")}, layer=int(lay))
    for arm, a in (b.get("arms") or {}).items():
        if not a:
            continue
        seg, slope = a.get("answered_holder_segments") or {}, a.get("year_site_slope") or {}
        for dec_name in ("D_acq", "D_wh"):
            vals = {"handover_jump": (seg.get(dec_name) or {}).get("handover_jump")}
            if dec_name == "D_acq":
                vals |= {"shift_itt": a.get("itt"), "shift_did_matched": a.get("matched"),
                         "year_site_slope_diff": slope.get("slope_arm_minus_acquisition")}
            _add_row(recs, scores, {**info, "unit": f"b{block}:{arm}:{dec_name}", "subject": f"b{block}",
                                    "block": block, "form": "valid_time", "arm": arm, "role": "native",
                                    "op": "controlled_read", "site": "C", "layer": str(read_layer),
                                    "decoder": dec_name}, vals, layer=read_layer)


def _decode_block(acq_rows, arm_rows, vecs, read_layer: int, write_layer: int, pca_k: int) -> dict:
    """Fit leave-group-out year decoders on correct acquisition rows and evaluate shifts and handovers by arm."""
    subjects = sorted({r["subject"] for r in acq_rows})
    n_groups = max(1, min(4, len(subjects)))
    grp = su.k_folds(subjects, None, n_groups)
    gold = lambda r: (r.get("labels") or {}).get("gold")
    acq_correct = [r for r in acq_rows if r.get("identity") == gold(r) and r.get("time") is not None]

    def fit(site, layer):
        out = {}
        for g in range(n_groups):
            tr = [r for r in acq_correct if grp[r["subject"]] != g and ("acquisition", r["unit"], site, layer) in vecs]
            if len(tr) < 2:
                continue
            X = np.asarray([vecs[("acquisition", r["unit"], site, layer)] for r in tr], float)
            mu, k = X.mean(0), min(pca_k, len(X) - 1, X.shape[1])
            V = np.linalg.svd(X - mu, full_matrices=False)[2][:k] if k > 0 else np.zeros((0, X.shape[1]))
            out[g] = {"mu": mu, "V": V}
            if len(V) and len(tr) >= 4:
                Z, Y = (X - mu) @ V.T, [float(r["time"]) for r in tr]
                by_h = defaultdict(list)
                for r, z in zip(tr, Z):
                    by_h[(r["subject"], gold(r))].append(z)
                gm = {h: np.mean(zs, axis=0) for h, zs in by_h.items()}
                out[g].update(acq=fit_affine(Z, Y, "ols"),
                              wh=fit_affine([z - gm[(r["subject"], gold(r))] for r, z in zip(tr, Z)], Y, "ols"),
                              means=gm)
        return out

    def decode(arm, r, site, layer, decs, within=False):
        d, v = decs.get(grp.get(r["subject"], 0)), vecs.get((arm, r["unit"], site, layer))
        if v is None or d is None or not len(d["V"]) or "acq" not in d:
            return None
        z = (v - d["mu"]) @ d["V"].T
        if not within:
            return float(d["acq"].predict(z)[0])
        gm = d["means"].get((r["subject"], gold(r)))
        return float(d["wh"].predict(z - (gm if gm is not None else np.mean(list(d["means"].values()), axis=0)))[0])

    decs = {"C": fit("C", read_layer), "Y": fit("Y", write_layer)}
    layer = {"C": read_layer, "Y": write_layer}
    pts = lambda arm, rows, site, within: [(float(r["time"]), y) for r in rows if r.get("time") is not None
                                          and (y := decode(arm, r, site, layer[site], decs[site], within)) is not None]
    validity = {f"{s}@L{layer[s]}": {"D_acq": {"r2": _r2(pts("acquisition", acq_correct, s, False))},
                                     "D_wh": {"r2": _r2(pts("acquisition", acq_correct, s, True))}} for s in ("C", "Y")}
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
        every, ctrl = defaultdict(list), defaultdict(list)
        for r in rs:
            if r.get("period") != period or r["unit"] not in acq_by_u:
                continue
            ya, yb = decode(arm, r, "C", read_layer, decs["C"]), decode("acquisition", acq_by_u[r["unit"]], "C", read_layer, decs["C"])
            if ya is not None and yb is not None:
                every[r["subject"]].append((r, orient * (ya - yb)))
                if r.get("identity") == gold(r):
                    ctrl[r["subject"]].append((r, orient * (ya - yb)))
        matched = defaultdict(list)
        for s, items in every.items():
            h = handover.get(s)
            for r, d in items:
                others = [(cr, cd) for cr, cd in ctrl.get(s, []) if cr["unit"] != r["unit"]]
                if others:
                    best = min(others, key=lambda x: abs(abs(x[0]["time"] - h) - abs(r["time"] - h)) if h is not None
                               else abs(x[0]["time"] - r["time"]))
                    matched[s].append(d - best[1])
        mean = lambda by: float(np.mean([np.mean(v) for v in by.values()])) if by else None
        holder = "B" if forward else "A"
        segments = {}
        for name, within in (("D_acq", False), ("D_wh", True)):
            side = {0: [], 1: []}
            for r in rs:
                if r.get("time") is None or r["subject"] not in handover or not (r.get("labels") or {}).get(holder) \
                        or r.get("identity") != r["labels"][holder]:
                    continue
                if (yh := decode(arm, r, "C", read_layer, decs["C"], within)) is not None:
                    h = handover[r["subject"]]
                    side[0 if r.get("period") == 0 else 1].append((float(r["time"]) - h, yh - h))
            ia, ib = _line(side[0], 1), _line(side[1], 1)
            segments[name] = {"handover_jump": ia - ib if ia is not None and ib is not None else None}
        sa, sb = _line(pts(arm, rs, "Y", False), 0), _line(pts("acquisition", acq_rows, "Y", False), 0)
        arms_out[arm] = {"itt": mean({s: [d for _, d in v] for s, v in every.items()}), "matched": mean(matched), "answered_holder_segments": segments,
                         "year_site_slope": {"slope_arm_minus_acquisition": sa - sb if sa is not None and sb is not None else None}}
    return {"validity": validity, "arms": arms_out}


def _run_controlled_wp(cfg: DictConfig, out: Path, info: dict) -> None:
    """Per-block year decoding on the adapters and evaluation rows of a learning/order run."""
    from src.interventions import capture
    from src.methods.lora import LoraRecipe, adapter_scan
    from src.models import load_model

    e, run = cfg.study, Path(cfg.study.inputs.learning_run)
    dated = [r for r in su.read_rows(run / "rows.jsonl") if r.get("form") == "valid_time" and r.get("time") is not None]
    blocks = sorted({int(r["block"]) for r in dated if r.get("block") is not None})[:e.get("limit") or None]
    recs, scores = [], []
    if not blocks:
        return _emit(recs, scores, out)
    manifest = read_json(run / "manifest.json")["runs"][-1]["config"]["study"]
    lm = load_model(cfg.model)
    n = len(lm.layers)
    read_layer, write_layer = n - 1, n // 2
    layers = sorted({read_layer, write_layer})
    with adapter_scan(lm, LoraRecipe(**manifest["recipe"]), seed=int(manifest.get("lora_init", 20261023))) as load:
        for block in blocks:
            by_arm = defaultdict(list)
            for r in dated:
                if int(r["block"]) == block:
                    by_arm[r["arm"]].append(r)
            if not by_arm["acquisition"]:
                continue
            vecs = {}
            for arm in ("acquisition", "NL", "OL", "OL+RB"):
                ad = run / "adapters" / f"block{block}" / arm / "adapter.pt"
                if not by_arm[arm] or not ad.exists():
                    continue
                load(ad)
                for r in by_arm[arm]:
                    ids = list(lm.tokenize(r.get("prompt") or f"In {int(r['time'])}, who was the holder for {r['subject']}?").input_ids)
                    pos = sorted({len(ids) - 1, max(0, len(ids) - 2)})
                    acts = capture(lm, [ids], pos, layers=layers)[:, 0]
                    for i, l in enumerate(layers):
                        vecs[(arm, r["unit"], "C", l)] = acts[i, pos.index(len(ids) - 1)].float().cpu().numpy()
                        vecs[(arm, r["unit"], "Y", l)] = acts[i, pos.index(max(0, len(ids) - 2))].float().cpu().numpy()
            res = _decode_block(by_arm["acquisition"], {k: by_arm[k] for k in ("NL", "OL", "OL+RB")}, vecs,
                                read_layer, write_layer, int(e.pca_k))
            controlled_rows(block, res, info, read_layer, recs, scores)
    _emit(recs, scores, out)


MODES = {"paired_offset": _run_paired_offset, "offset_crossing": _run_offset_crossing,
         "decoder_power": _run_decoder_power, "cue_geometry": _run_cue_geometry, "purity": _run_purity,
         "controlled_wp": _run_controlled_wp}


def run(cfg: DictConfig, out: Path) -> None:
    MODES[cfg.study.mode](cfg, out, run_info(cfg))


STAGES = {"run": run, "estimate": partial(estimate, module=sys.modules[__name__]), "fit_frame_year": fit_frame_year}
