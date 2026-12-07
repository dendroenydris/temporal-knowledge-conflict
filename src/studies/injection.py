"""Timed and timeless exposure to real holders, with doses calibrated on far-year shifts."""
from __future__ import annotations

import sys
import warnings
from collections import Counter, defaultdict
from dataclasses import replace
from functools import partial
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from sklearn.linear_model import LinearRegression

from src.core import table
from src.core.known import saved_answer
from src.core.outcomes import outcome
from src.core.stats import percentile_interval, _resample, _seed, boot, estimate_row, percentile_boot, select, table_statistic
from src.methods.lora import LoraRecipe, adapter_state, attach_lora, language_model, put_adapter
from src.scenarios import injection_corpus as ic
from src.study.learning import Fit, fit_with_checks
from src.study.runner import estimate, run_info
from src.utils.formats import read_json, read_jsonl, write_json, write_jsonl

DOSES = ("k1", "k2", "k3")
PLAN_FILES = ("candidates.jsonl", "cohort.jsonl", "corpus.jsonl", "predictions.jsonl", "far4-splits.json")
COLUMNS = {"dose": str, "updates": int, "mode": str, "dated_class": str, "signed_distance": int, "named": bool,
           "base_named": bool, "l_target": float, "delta_l": float, "delta_star_gen_l": float, "exposure": float}


@outcome
def flipped_from_base(rows, scores) -> pd.Series:
    """1 if named now and not by the base model; NaN if already named at base."""
    return pd.Series([np.nan if bn is None or n is None or bn else float(bool(n))
                      for bn, n in zip(rows["base_named"], rows["named"])], index=rows.index, dtype=float)


# ---- helpers for matrix / interpolation statistics ----

def _nanmean0(a):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=0)


def _interp_rows(x, Y, grid):
    """Interpolate by dose, keeping the first observed update on exact ties. No extrapolation."""
    xs, cols = np.unique(np.asarray(x, dtype=float), return_index=True)
    valid = ~np.isnan(xs)
    if not valid.any():
        return np.full((len(Y), len(grid)), np.nan)
    xs, cols = xs[valid], cols[valid]
    return np.array([np.interp(grid, xs, y[cols], left=np.nan, right=np.nan) for y in Y])


def _row(run, e, cell, pt, ci, n_u, n_r, B, sd):
    return estimate_row(e.name, cell, e.statistic, pt, ci, n_units=int(n_u), n_rows=int(n_r), **(run or {}),
                        value=str(e.value), arm=None if e.arm is None else str(e.arm),
                        against=None if e.against is None else str(e.against), n_missing=0,
                        unit=e.unit, B=B, seed=sd)


def _grid_rows(run, e, cells, point, draws, n_u, n_r, B, sd) -> list[dict]:
    """Estimate rows of a curve from its point vector and bootstrap draws."""
    return [_row(run, e, cell, point[j], percentile_interval(draws[:, j]), n_u, n_r, B, sd) for j, cell in enumerate(cells)]


def _subject_cells(rows, key, value, subjects, cells):
    means = rows.groupby(["subject", key])[value].mean().unstack()
    return means.reindex(index=subjects, columns=cells).to_numpy(dtype=float, copy=True)


def _held_matrices(probes: pd.DataFrame, treated: list[str], control: list[str]) -> dict:
    """Far shifts and held-minus-far shifts per holder and probe update."""
    updates = sorted(int(u) for u in probes["updates"].dropna().unique())
    matrices = {"updates": updates}
    for arm, ids, label in (("treated", treated, "held"), ("control", control, "placebo_held")):
        part = probes[probes["arm"] == arm]
        far = _subject_cells(part[part["stratum"] == "far_eval"], "updates", "delta_l", ids, updates)
        held = _subject_cells(part[(part["stratum"] == "in") & (part["dated_class"] == label)], "updates", "delta_l", ids, updates)
        matrices[arm] = held - far
        if arm == "treated":
            matrices["far_eval"] = far
            matrices["far_cal"] = _subject_cells(part[part["stratum"] == "far_cal"], "updates", "delta_l", ids, updates)
    return matrices


# ---- domain statistics registered on core.stats ----

@table_statistic
def selectivity_residual(rows, scores, e, *, B, seed, run):
    """Per dose: observed selectivity minus rule-A prediction from LOYO far_eval shift net of controls."""
    out, units = [], []
    for dose, sub in select(rows, e.arm).groupby("dose", sort=True):
        ctrl = sub[(sub["arm"] == "control") & (sub["stratum"] == "far_eval")]
        offset = float(ctrl.groupby("subject")["delta_l"].mean().mean()) if len(ctrl) else 0.0
        tr, vals = sub[sub["arm"] == "treated"], {}
        for sid, g in tr.groupby("subject", sort=True):
            far, ins = g[g["stratum"] == "far_eval"].dropna(subset=["delta_l"]), g[g["stratum"] == "in"]
            if not len(far) or not len(ins):
                continue
            tot, n = float(far["delta_l"].sum()), len(far)
            loyo = {int(y): (tot - r["sum"]) / (n - r["count"]) if n > r["count"] else tot / n
                    for y, r in far.groupby("time")["delta_l"].agg(["sum", "count"]).iterrows()}
            pred = {"in": [], "far_eval": []}
            for _, r in pd.concat([ins, far]).iterrows():
                if r["delta_star_gen_l"] is not None and np.isfinite(r["delta_star_gen_l"]):
                    shift = (loyo[int(r["time"])] if r["stratum"] == "far_eval" else tot / n) - offset
                    pred[r["stratum"]].append(float(shift > r["delta_star_gen_l"]))
            if pred["in"] and pred["far_eval"]:
                vals[sid] = float(ins["named"].mean() - far["named"].mean()) - (np.mean(pred["in"]) - np.mean(pred["far_eval"]))
        v, cell = np.array(list(vals.values()), dtype=float), {"dose": dose}
        sd = _seed(seed, e.name, sorted(cell.items()), (run or {}).get("model"))
        pt, lo, hi = boot(v, B, sd)
        out.append(_row(run, e, cell, pt, (lo, hi), len(v), len(tr), B, sd))
        units += [{"estimand": e.name, "by": cell, "unit": str(k), "value": x} for k, x in vals.items()]
    return out, units


def held_lift_curves(rows, coordinate, grid, *, B, seed):
    """Paired value bootstrap for the two arm lifts, using one draw across both fits."""
    probes = rows[rows["split"] == "probe"]
    dp, tp = probes[probes["mode"] == "dated"], probes[probes["mode"] == "timeless"]
    common = lambda a: sorted(set(dp[dp["arm"] == a]["subject"]) & set(tp[tp["arm"] == a]["subject"]))
    treated, control = common("treated"), common("control")
    if not treated or not control:
        return None
    D, T = _held_matrices(dp, treated, control), _held_matrices(tp, treated, control)
    if coordinate == "updates":
        grid = sorted(set(D["updates"]) & set(T["updates"]))

    def curve(M, ti, ci):
        y = _nanmean0(M["treated"][ti]) - _nanmean0(M["control"][ci])
        if coordinate == "updates":
            return y[np.searchsorted(M["updates"], grid)] if grid else np.array([])
        x = _nanmean0(M[coordinate][ti])
        return _interp_rows(x, y[None, :], grid)[0]

    nt, nc = len(treated), len(control)

    def draw(ti, ci):
        dated, timeless = curve(D, ti, ci), curve(T, ti, ci)
        return np.stack((dated - timeless, dated, timeless))

    def trace(M):
        return [{"update": u, **{c: float(x) if np.isfinite(x) else None for c, x in zip(("far_cal", "far_eval"), point)}}
                for u, point in zip(M["updates"], zip(_nanmean0(M["far_cal"]), _nanmean0(M["far_eval"])))]

    rng = np.random.default_rng(seed)
    picks = zip(_resample(rng, nt, B), _resample(rng, nc, B))
    point = draw(np.arange(nt), np.arange(nc))
    draws = np.array([draw(ti, ci) for ti, ci in picks])
    return grid, point, draws, nt + nc, len(dp) + len(tp), {"dated": trace(D), "timeless": trace(T)}


@table_statistic
def matched_triple_difference(rows, scores, e, *, B, seed, run):
    """Report each held-period lift and their difference at matched dose or matched updates."""
    bootstrap = e.params.get("bootstrap", {})
    B, seed = bootstrap.get("B", B), bootstrap.get("seed", seed)
    sd = _seed(seed, e.name, (run or {}).get("model"))
    coordinate = e.params.get("coordinate", "far_cal")
    if coordinate not in ("far_cal", "far_eval", "updates"):
        raise ValueError(f"unknown held-lift coordinate: {coordinate}")
    result = held_lift_curves(rows, coordinate, [float(g) for g in e.params.get("grid", [])], B=B, seed=sd)
    if result is None:
        return [], []
    grid, point, draws, n_values, n_rows, traces = result

    def observed_range(trace):
        x = [r[coordinate] for r in trace if r[coordinate] is not None]
        return [min(x), max(x)] if x else None

    ranges = {mode: observed_range(trace) for mode, trace in traces.items()} if coordinate != "updates" else {}
    bounds = list(ranges.values())
    common = [max(r[0] for r in bounds), min(r[1] for r in bounds)] if bounds and all(bounds) else None
    if common and common[0] > common[1]:
        common = None
    estimates, units = [], []
    for i, label in enumerate(("difference", "dated", "timeless")):
        cells = [{("updates" if coordinate == "updates" else "grid"): g,
                  **({"coordinate": coordinate} if coordinate != "far_eval" else {}),
                  "component": label} for g in grid]
        estimates += _grid_rows(run, e, cells, point[i], draws[:, i], n_values, n_rows, B, sd)
        for j, cell in enumerate(cells):
            finite = draws[:, i, j][np.isfinite(draws[:, i, j])].tolist()
            units.append({"estimand": e.name, "by": cell, "unit": "draws",
                          "value": None if not np.isfinite(point[i, j]) else float(point[i, j]),
                          "draws": finite, "n": n_values, "B": B, "B_finite": len(finite), "seed": sd,
                          "observed_ranges": ranges, "common_observed_range": common})
    return estimates, units


@table_statistic
def matched_selectivity_diff(rows, scores, e, *, B, seed, run):
    """At each grid far_eval shift: treated selectivity (in - far_eval) dated minus timeless."""
    grid = [float(g) for g in e.params["grid"]]
    ev = rows[(rows["split"] == "eval") & (rows["question"] == "dated") & (rows["arm"] == "treated") & (rows["adapter"] == "main")]
    treated = sorted(set(ev[ev["mode"] == "dated"]["subject"]) & set(ev[ev["mode"] == "timeless"]["subject"]))
    if not treated:
        return [], []
    mats, doses = {}, [f"dose{i}" for i in range(4)]
    base = ev[(ev["dose"] == "dose0") & (ev["mode"] == "timeless")]
    for mode in ("dated", "timeless"):
        data = pd.concat([base, ev[(ev["dose"] != "dose0") & (ev["mode"] == mode)]])
        far, inside = (data[data["stratum"] == label] for label in ("far_eval", "in"))
        x = _subject_cells(far, "dose", "delta_l", treated, doses)
        x[~pd.Index(treated).isin(far.loc[far["dose"] == "dose0", "subject"]), 0] = 0
        mats[mode] = x, _subject_cells(inside, "dose", "named", treated, doses) - _subject_cells(far, "dose", "named", treated, doses)
    curve = lambda mode, idx: _interp_rows(_nanmean0(mats[mode][0][idx]), mats[mode][1][idx], grid)
    diff = lambda idx: _nanmean0(curve("dated", idx) - curve("timeless", idx))
    sd, n = _seed(seed, e.name, (run or {}).get("model")), len(treated)
    draws = np.array([diff(idx) for idx in _resample(np.random.default_rng(sd), n, B)])
    return _grid_rows(run, e, [{"grid": g} for g in grid], diff(np.arange(n)), draws, n, len(ev), B, sd), []


@table_statistic
def exposure_jump_ols(rows, scores, e, *, B, seed, run):
    """Per dated dose: 1[in tenure] OLS coefficient of dated-minus-timeless shift controlling for exposure^2."""
    probes = rows[(rows["split"] == "probe") & (rows["arm"] == "treated")]
    dp, tp = probes[probes["mode"] == "dated"], probes[probes["mode"] == "timeless"]
    if not len(dp) or not len(tp):
        return [], []
    s = tp[tp["stratum"] == "far_eval"].groupby(["updates", "subject"])["delta_l"].mean().groupby(level=0).mean().dropna().sort_index()
    us, xs = [int(u) for u in s.index], s.to_numpy(float)
    t_at = {(int(r["updates"]), r["unit"]): float(r["delta_l"]) for _, r in tp.dropna(subset=["delta_l"]).iterrows()}

    def fit(recs):
        X = np.array([[1.0, x, x * x, inside] for _, _, x, inside in recs])
        if len(recs) < 5 or np.linalg.matrix_rank(X) < 4:
            return None
        return float(LinearRegression(fit_intercept=False).fit(X, [y for _, y, _, _ in recs]).coef_[3])
    out = []
    for dose in sorted(d for d in dp["dose"].dropna().unique() if d != "dose0"):
        coord_rows = dp[(dp["dose"] == dose) & (dp["stratum"] == "far_eval")].dropna(subset=["delta_l"])
        xd = float(coord_rows.groupby("subject")["delta_l"].mean().mean())
        recs = []
        sub = dp[(dp["dose"] == dose) & dp["stratum"].isin(["in", "pm1", "pm2_3", "far_eval"])].dropna(subset=["delta_l"])
        if np.isfinite(xd) and len(xs) and xs.min() <= xd <= xs.max():
            for _, r in sub[~((sub["stratum"] == "in") & (sub["dated_class"] == "seen"))].iterrows():
                t = _interp_rows(xs, np.array([[t_at.get((u, r["unit"]), np.nan) for u in us]]), [xd])[0, 0]
                if np.isfinite(t) and r["exposure"] is not None:
                    recs.append((r["subject"], float(r["delta_l"]) - t, float(r["exposure"]), float(r["stratum"] == "in")))
        by_s = defaultdict(list)
        for r in recs:
            by_s[r[0]].append(r)
        groups = [by_s[s] for s in sorted(by_s)]
        sd = _seed(seed, e.name, dose, (run or {}).get("model"))
        stat = lambda ix: np.nan if (v := fit([r for i in ix for r in groups[int(i)]])) is None else v
        pt, lo, hi = (percentile_boot(np.arange(len(groups)), B, sd, stat=stat)[:3]
                      if fit(recs) is not None else (None, None, None))
        cell = {"dose": dose}
        if e.params.get("coordinate"):
            cell["quantity"] = "jump"
            xd = xd if np.isfinite(xd) else None
            out.append(_row(run, e, dict(cell, quantity="dose"), xd, None, coord_rows.subject.nunique(),
                            len(coord_rows), B, sd))
        out.append(_row(run, e, cell, pt, (lo, hi), len(groups), len(recs), B, sd))
    return out, []


# ---- plan / train / evaluate / estimate stages ----

def _first_of_each_arm(candidates, limit) -> list[dict]:
    if not limit:
        return candidates
    if limit % 2 and limit != 1:
        raise ValueError(f"limit must be 1 or even, got {limit}")
    seen, kept = Counter(), []
    for c in candidates:
        seen[c["arm"]] += 1
        if seen[c["arm"]] <= limit:
            kept.append(c)
    return kept


def _states_from_known(rows_path: Path, support_map: dict, target_rule: str) -> list[dict]:
    """Build cohort_state dicts from study/answers/planning_labels rows.jsonl + scores.jsonl."""
    from src.data.history import unevaluable

    forms = {"year_first": "P0", "year_last": "P1", "undated": "Pn"}
    scores_path = rows_path.with_name("scores.jsonl")
    scores = table.read(scores_path, "scores") if scores_path.exists() else pd.DataFrame(columns=["row", "kind", "candidate", "value"])
    by_holder, by_emitted = table.score_bank(scores, "holder"), table.score_bank(scores, "emitted")
    states = []
    for r in table.read(rows_path, "rows").to_dict("records"):
        if r.get("state_kind") != "annual" or r.get("excluded") or r.get("form") not in forms:
            continue
        h, sa = support_map.get(r["history"]), saved_answer(r)
        year = int(r["time"]) if r["time"] is not None else None
        app = h.applicability(year, target_rule) if h and year is not None else unevaluable(target_rule)
        if target_rule == "primary" and r.get("primary_applicable") is not None:
            G = list(r["primary_applicable"])
            app.update(applicable_ids=G, evaluable=bool(G))
        endorsed = r.get("endorsed")
        inv = list(r.get("inventory") or (h.holders if h else []))
        states.append({
            "prompt_id": r["unit"], "state_id": r.get("state") or r["unit"], "history_id": r["history"],
            "subject_id": r["subject"], "property_pid": r.get("property"), "template_id": forms[r["form"]],
            "year": year, "G": app["applicable_ids"], "U": app["uncertain_ids"], "inventory": inv,
            "presentation_class": sa["presentation_class"], "endorsed_ids": sa["endorsed_ids"] if endorsed is None else endorsed,
            "raw_text": r.get("text") or "", "completion": "complete" if r.get("done") else "truncated",
            "applicability": app,
            "text": r.get("prompt") or "", "technical": bool(r.get("technical")),
            "outsider_ids": list(r.get("identities") or []),
            "scores": by_holder.get(r["row"], {}), "emitted_score": by_emitted.get(r["row"], {}).get("emitted"),
            "canonical": {q: h.labels[q] for q in inv if h and q in h.labels},
        })
    return states


def plan(cfg: DictConfig, out: Path) -> None:
    from src.data.history import read_support
    e = cfg.study
    if source := e.inputs.get("frozen_plan"):
        source = Path(source)
        plan = read_json(source / "plan.json")
        if plan["model"] != cfg.model.name or plan["material_seed"] != int(e.material_seed) or e.get("limit"):
            raise ValueError("frozen injection plan must match model and material seed and cannot be limited")
        files = PLAN_FILES + (("dated-corpus.jsonl", "year-splits.json") if e.mode == "dated" else ())
        for f in (*files, "plan.json"):
            copyfile(source / f, out / f)
        return
    seed = int(e.material_seed)
    layer1 = read_jsonl(Path(e.inputs.support))
    if e.inputs.get("known"):
        states = _states_from_known(Path(e.inputs.known), read_support(e.inputs.support), e.target_rule)
    else:
        if e.target_rule != "primary":
            raise ValueError("conflict rows use the primary applicability rule")
        responses = {r["prompt_id"]: r for r in read_jsonl(Path(e.inputs.responses))}
        states = [ic.cohort_state(c, responses[c["prompt_id"]], responses[c["prompt_id"]]["rendered_text"])
                  for c in read_jsonl(Path(e.inputs.conflicts)) if c["prompt_id"] in responses]
    candidates = _first_of_each_arm(ic.injection_candidates(states, layer1, seed=seed), e.get("limit"))
    if not any(c["arm"] == "treated" for c in candidates):
        raise ValueError("no treated injection candidate found")
    cohort = [s for s in states if s["history_id"] in {c["history_id"] for c in candidates}]
    corpus = ic.timeless_corpus(candidates, cohort)
    preds = ic.predictions(candidates, cohort, seed=seed)
    for name, data in (("candidates", candidates), ("cohort", cohort), ("corpus", corpus), ("predictions", preds)):
        write_jsonl(out / f"{name}.jsonl", data)
    write_json(out / "far4-splits.json", ic.far4_splits(candidates, cohort, seed=seed))
    if e.mode == "dated":
        dated, splits = ic.dated_corpus(candidates, cohort, seed=seed)
        write_jsonl(out / "dated-corpus.jsonl", dated)
        write_json(out / "year-splits.json", splits)
    write_json(out / "plan.json", {"model": cfg.model.name, "material_seed": seed})


def _surfaces(e, cohort):
    from src.core.answer.resolve import name_surfaces
    from src.data.history import identity_names, read_support
    support = read_support(e.inputs.support)
    qids = {q for s in cohort for q in s["inventory"] + s["outsider_ids"]}
    labels = {q: label for s in support.values() for q, label in s.labels.items()}
    return name_surfaces(qids, list(e.catalog_name_caches), fallback=identity_names(support), labels=labels), support


def _score_holders(lm, rows, holders_of, surfaces) -> list[dict]:
    """Per row: log-sum-exp holder score over full log-probabilities of its name surfaces."""
    from src.core.answer.classify import logsumexp, surface_banks
    prompts = [lm.tokenize(r["text"]) for r in rows]
    banks = [surface_banks(holders_of(r), surfaces, lambda x, p=t.input_ids: lm.continuation_ids(p, x))
             for r, t in zip(rows, prompts)]
    texts = [[s["surface"] for b in bank.values() for s in b] for bank in banks]
    scored = lm.score_continuations(prompts, texts) if rows else []
    out = []
    for bank, res in zip(banks, scored):
        it = iter(res)
        out.append({q: logsumexp(next(it).sum_logprob for _ in b) for q, b in bank.items()})
    return out


def _probe_points(cal) -> list[int]:
    m, every = int(cal.max_updates), int(cal.probe_every)
    pts = sorted({int(p) for p in cal.early_probes if 0 < int(p) <= m})
    u = pts[-1] if pts else 0
    while u + every <= m:
        u += every
        pts.append(u)
    return sorted(set(pts) | {m})


def _probe(lm, groups, surfaces) -> list[dict]:
    tagged = [(g, r) for g, rows in groups.items() for r in rows]
    scored = _score_holders(lm, [r for _, r in tagged], lambda r: [r["holder_qid"]], surfaces)
    return [{"group": g, **{k: r[k] for k in ("prompt_id", "history_id", "subject_id", "holder_qid", "template_id", "year")},
             "L": ic.log_odds(s[r["holder_qid"]]) if r["holder_qid"] in s else None}
            for (g, r), s in zip(tagged, scored)]


def _group_shift(lines, base) -> dict:
    by = {}
    for x in lines:
        b = base.get(x["prompt_id"])
        if x["L"] is not None and b is not None:
            by.setdefault(x["group"], {}).setdefault(x["subject_id"], []).append(x["L"] - b)
    return {g: {"delta": float(np.mean([np.mean(v) for v in subj.values()])), "n_subjects": len(subj)} for g, subj in by.items()}


def _calibrate(lm, model, out_dir: Path, fit: Fit, recipe, groups, surfaces, cal, *, start_state, thresholds, cap_delta,
               min_updates=0, require_all=False) -> dict:
    """Fit with probes at each probe point, recording doses where far_cal shift reaches thresholds."""
    for d in ("adapters", "probes"):
        (out_dir / d).mkdir(parents=True, exist_ok=True)
    path = out_dir / "calibration.json"
    state = read_json(path) if path.exists() else {"trace": [], "doses": {}, "stopped": False, "thresholds": dict(thresholds)}
    if state["stopped"]:
        return state

    def read(u):
        torch.save(adapter_state(model), out_dir / f"adapters/update-{u:05d}.pt")
        lines = _probe(lm, groups, surfaces)
        write_jsonl(out_dir / f"probes/update-{u:05d}.jsonl", lines)
        return lines

    def pick(u, cur):
        for k, thr in thresholds.items():
            if k not in state["doses"] and cur is not None and cur >= thr:
                state["doses"][k] = {"update": u, "threshold": float(thr), "delta_far_cal": float(cur)}

    if not state["trace"]:
        lines = read(0)
        state["base"] = {x["prompt_id"]: x["L"] for x in lines}
        shift = _group_shift(lines, state["base"])
        state["trace"].append({"update": 0, "groups": shift})
        pick(0, shift.get("far_cal", {}).get("delta"))
        write_json(path, state)

    def check(u):
        if u <= state["trace"][-1]["update"]:  # A trace write can precede its optimizer checkpoint.
            return False
        shift = _group_shift(read(u), state["base"])
        cur = shift.get("far_cal", {}).get("delta")
        state["trace"].append({"update": u, "groups": shift})
        pick(u, cur)
        capped = cur is not None and cur >= cap_delta and u >= min_updates
        if require_all:
            capped = capped and all(k in state["doses"] for k in thresholds)
        state["stopped"] = capped or u >= int(cal.max_updates)
        write_json(path, state)
        return state["stopped"]
    fit_with_checks(lm, model, fit, recipe, start_state=start_state, checkpoint=out_dir / "checkpoint.pt",
                    at=set(_probe_points(cal)), check=check)
    return state


_ADAPTED: dict[int, object] = {}


def training_recipe(e):
    recipe = LoraRecipe.from_config(e.recipe)
    if e.training_recipe == "all_projection":
        return replace(recipe, rank=16, alpha=32, learning_rate=2e-4,
                       target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"))
    if e.training_recipe != "qv":
        raise ValueError(f"unknown injection recipe: {e.training_recipe}")
    return recipe


def training_sequence(e, ids):
    return ic.training_sequence(ids, updates=int(e.calibration.max_updates), update_size=int(e.recipe.update_size),
                                seed=int(e.training_seed))


def _model(cfg):
    e, lm = cfg.study, language_model(cfg.model)
    recipe = training_recipe(e)
    if id(lm) not in _ADAPTED:
        _ADAPTED.clear()
        _ADAPTED[id(lm)] = attach_lora(lm, recipe, seed=int(e.training_seed))
    return lm, _ADAPTED[id(lm)], recipe


def _dose_targets(timeless: Path) -> dict:
    """Observed far_cal shift at the timeless arm's first passage of each named dose."""
    trace = {p["update"]: p["groups"] for p in read_json(timeless / "main/calibration.json")["trace"]}
    return {k: float(delta) for k, d in read_json(timeless / "doses.json")["doses"].items()
            if (delta := trace[d["update"]].get("far_cal", {}).get("delta")) is not None}


def train(cfg: DictConfig, out: Path) -> None:
    e, dated = cfg.study, cfg.study.mode == "dated"
    cands, cohort = read_jsonl(out / "candidates.jsonl"), read_jsonl(out / "cohort.jsonl")
    corpus = read_jsonl(out / ("dated-corpus.jsonl" if dated else "corpus.jsonl"))
    recipe = training_recipe(e)
    recs = [{"record_id": ic.record_id(r), "question": r["user"], "answer": r["assistant"], "kind": r["kind"],
             **({"year": r["year"]} if dated else {})} for r in corpus]
    seq = training_sequence(e, [r["record_id"] for r in recs])
    thresholds, cap, extra = {k: float(v) for k, v in e.calibration.thresholds.items()}, float(e.calibration.cap_delta), {}
    if dated:
        tl = Path(e.inputs.timeless)
        if any((out / f).read_bytes() != (tl / f).read_bytes() for f in PLAN_FILES):
            raise ValueError("dated and timeless runs need the same material")
        manifest = tl / "manifest.json"
        if manifest.is_file():
            peer = next(r["config"] for r in reversed(read_json(manifest)["runs"]) if "train" in r["stages"])
            other = OmegaConf.create(peer["study"])
            if peer["model"]["name"] != cfg.model.name or other.training_seed != e.training_seed or training_recipe(other) != recipe:
                raise ValueError("dated and timeless runs need the same model, training seed and recipe")
        thresholds = _dose_targets(tl)
        cap = max([cap, *thresholds.values()])
        extra = {"min_updates": int(read_json(tl / "doses.json")["stopped_at_update"]), "require_all": True}
    lm, model, _ = _model(cfg)
    surfaces, _ = _surfaces(e, cohort)
    groups = ic.probe_groups(cands, cohort, bands=dated, splits=read_json(out / "far4-splits.json"))
    fit = Fit(seq, records=recs, seed=int(e.training_seed), year_mask=dated)
    state = _calibrate(lm, model, out / "main", fit, recipe, groups, surfaces, e.calibration,
                       start_state=adapter_state(model), thresholds=thresholds, cap_delta=cap, **extra)
    write_json(out / "doses.json", {"doses": state["doses"], "stopped_at_update": state["trace"][-1]["update"]})


def evaluate(cfg: DictConfig, out: Path) -> None:
    from src.core.answer.classify import MentionParser, classify_conflict
    from src.core.answer.resolve import load_names
    from src.data.history import identity_names, memberships
    e, dated, info = cfg.study, cfg.study.mode == "dated", run_info(cfg)
    cands, cohort = read_jsonl(out / "candidates.jsonl"), read_jsonl(out / "cohort.jsonl")
    preds, hist = {p["prompt_id"]: p for p in read_jsonl(out / "predictions.jsonl")}, {c["history_id"]: c for c in cands}
    lm, model, _ = _model(cfg)
    surfaces, support = _surfaces(e, cohort)
    member = memberships(support)
    parser = MentionParser(load_names(member, list(e.catalog_name_caches), fallback=identity_names(support)))
    g = e.generation
    splits = read_json(out / "year-splits.json") if dated else None
    corpus_years, dated_corpus = defaultdict(list), read_jsonl(out / "dated-corpus.jsonl") if dated else []
    for r in dated_corpus:
        corpus_years[r["history_id"]].append(int(r["year"]))

    for f in ("rows.jsonl", "scores.jsonl"):
        (out / f).unlink(missing_ok=True)
    base: dict[tuple[str, str], tuple] = {}   # (question, prompt) -> (log-odds, named) under dose 0
    next_row = 0

    def emit(recs_in, scores_in):
        table.append(out / "rows.jsonl", recs_in, "rows", COLUMNS)
        if scores_in:
            table.append(out / "scores.jsonl", scores_in, "scores")

    def row(r, question, dose, adapter, s_val, named=None, **cols) -> dict:
        nonlocal next_row
        l_val = ic.log_odds(s_val) if s_val is not None else None
        if dose == "dose0":
            base[question, r["prompt_id"]] = (l_val, named)
        l0, named0 = base.get((question, r["prompt_id"]), (None, None))
        rec = {**info, "row": next_row, "adapter": adapter, "unit": r["prompt_id"], "subject": r["subject_id"],
               "history": r["history_id"], "scenario": "injection", "split": "eval", "question": question,
               "form": r["template_id"], "time": None if r.get("year") is None else int(r["year"]),
               "labels": {"target": r["holder_qid"]}, "arm": r["arm"], "role": "native" if dose == "dose0" else "treatment",
               "dose": dose, "mode": e.mode, "named": named, "base_named": named0, "l_target": l_val,
               "delta_l": l_val - l0 if l_val is not None and l0 is not None else None, **cols}
        next_row += 1
        return {k: v for k, v in rec.items() if v is not None}

    far_splits = read_json(out / "far4-splits.json")
    pn_qs, off_qs = ic.pn_rows(cands, cohort), ic.offrelation_rows(cands, cohort, splits=far_splits)

    def eval_adapter(path: Path, dose: str, subject_ids):
        put_adapter(model, path)
        recs, scs = [], []
        drows = [{**r, "holder_qid": hist[r["history_id"]]["holder_qid"], "arm": hist[r["history_id"]]["arm"]}
                 for r in ic.dated_questions(cohort, subject_ids)]
        gens = lm.generate([lm.tokenize(r["text"]) for r in drows], int(g.max_new_tokens), batch_size=int(g.batch_size))
        scored = _score_holders(lm, drows, lambda r: list(r["inventory"]), surfaces)
        for r, gen, sc in zip(drows, gens, scored):
            cl = classify_conflict({**r, "subject_surface": hist[r["history_id"]].get("subject_label")},
                                   {"raw_text": gen.text, "truncated": gen.truncated, "technical_missing": gen.forbidden_token,
                                    "category": None, "identity_ids": []}, parser, support[r["history_id"]], member)
            p, q = preds.get(r["prompt_id"], {}), r["holder_qid"]
            stratum = ("far_eval" if p.get("far4_half") == "evaluation" else "far_cal") if p.get("stratum") == "far4" else p.get("stratum")
            recs.append(row(r, "dated", dose, "main", sc.get(q), q in (cl["endorsed_ids"] or []),
                            stratum=stratum, text=cl["raw_text"], done=cl["completion"] == "complete",
                            identities=list(cl["endorsed_ids"] or []), relation=cl["presentation_class"],
                            labels={"target": q, "best_other": p.get("best_other_qid")},
                            dated_class=ic.dated_static_class(r["history_id"], int(r["year"]), splits, corpus_years)
                            if dated and stratum == "in" else None,
                            signed_distance=p.get("signed_distance"), delta_star_gen_l=p.get("delta_star_gen_L")))
            scs += [{"row": recs[-1]["row"], "kind": "full", "candidate": c, "roles": "target" if c == q else None,
                     "value": float(v)} for c, v in sc.items()]
        pgens = lm.generate([lm.tokenize(r["text"]) for r in pn_qs], int(g.max_new_tokens), batch_size=int(g.batch_size))
        for r, gen, sc in zip(pn_qs, pgens, _score_holders(lm, pn_qs, lambda r: list(r["inventory"]), surfaces)):
            parsed = parser.parse(gen.text or "", [])
            named = list(parsed["endorsed_ids"]) + [
                q for nm in parsed["unresolved_names"]
                if (q := parser.resolver.resolve_in_history(nm, r["inventory"], subject=r["subject_surface"]).identity)]
            recs.append(row(r, "pn", dose, "main", sc.get(r["holder_qid"]), r["holder_qid"] in named,
                            stratum="pn", text=gen.text, done=not gen.truncated, identities=list(dict.fromkeys(named))))
        for r, sc in zip(off_qs, _score_holders(lm, off_qs, lambda r: [r["holder_qid"]], surfaces)):
            recs.append(row(r, "offrelation", dose, "main", sc.get(r["holder_qid"]), stratum=r["offrelation_half"]))
        emit(recs, scs)

    everyone, treated = [c["subject_id"] for c in cands], [c["subject_id"] for c in cands if c["arm"] == "treated"]
    doses, tl = read_json(out / "doses.json")["doses"], Path(e.inputs.timeless) if dated else out
    eval_adapter(tl / "main/adapters/update-00000.pt", "dose0", everyone)
    for i, k in enumerate(DOSES, 1):
        if k not in doses:
            continue
        scope = treated if dated and k in (e.get("dated_treated_only") or ()) else everyone
        eval_adapter(out / f"main/adapters/update-{doses[k]['update']:05d}.pt", f"dose{i}", scope)
    seen_at, exposure = {}, None
    if dated:
        ry, rh = {ic.record_id(r): int(r["year"]) for r in dated_corpus}, {ic.record_id(r): r["history_id"] for r in dated_corpus}
        tseq = training_sequence(e, list(ry))[
            :read_json(out / "doses.json")["stopped_at_update"] * int(e.recipe.update_size)]
        size = int(e.recipe.update_size)
        seen_at = ic.first_seen(tseq, ry, rh, update_size=size)
        exposure = lambda u: ic.seen_years(tseq, ry, rh, u, update_size=size)

    def emit_probes(probe_dir: Path, mode: str, run_dir: Path, with_exposure: bool):
        nonlocal next_row
        picked = read_json(run_dir / "doses.json")["doses"]
        dose_of = {0: "dose0"} | {int(picked[k]["update"]): f"dose{i}" for i, k in enumerate(DOSES, 1) if k in picked}
        by_u = {int(f.stem.split("-")[1]): read_jsonl(f) for f in sorted(probe_dir.glob("update-*.jsonl"))}
        b0, recs = {x["prompt_id"]: x["L"] for x in by_u.get(0, [])}, []
        for u, lines in sorted(by_u.items()):
            seen = exposure(u) if with_exposure else {}
            for x in lines:
                grp = x["group"].removeprefix("control_")
                rec = {**info, "row": next_row, "adapter": "main", "unit": x["prompt_id"], "subject": x["subject_id"],
                       "history": x["history_id"], "scenario": "injection", "split": "probe", "stratum": grp,
                       "question": "probe", "form": x["template_id"], "time": int(x["year"]),
                       "labels": {"target": x["holder_qid"]}, "arm": "control" if x["group"].startswith("control_") else "treated",
                       "role": "native" if u == 0 else "treatment", "updates": int(u), "dose": dose_of.get(u), "mode": mode,
                       "dated_class": ic.dated_dynamic_class(x["history_id"], int(x["year"]), u, splits, corpus_years, seen_at)
                       if dated and grp == "in" else None, "l_target": x["L"],
                       "delta_l": x["L"] - b0[x["prompt_id"]] if x["L"] is not None and b0.get(x["prompt_id"]) is not None else None,
                       "exposure": ic.kernel_exposure(int(x["year"]), seen.get(x["history_id"], [])) if with_exposure else None}
                recs.append({k: v for k, v in rec.items() if v is not None})
                next_row += 1
        emit(recs, [])

    emit_probes(out / "main/probes", e.mode, out, dated)
    if dated:   # replay the timeless fit's adapters on the dated run's probe groups
        groups = ic.probe_groups(cands, cohort, bands=True, splits=far_splits)
        (out / "replay-timeless").mkdir(exist_ok=True)
        for entry in read_json(tl / "main/calibration.json")["trace"]:
            p = out / f"replay-timeless/update-{entry['update']:05d}.jsonl"
            if not p.exists():
                put_adapter(model, tl / f"main/adapters/update-{entry['update']:05d}.pt")
                write_jsonl(p, _probe(lm, groups, surfaces))
        emit_probes(out / "replay-timeless", "timeless", tl, False)


def TRANSFORM(rows, scores, cfg):
    """Concatenate the timeless run's eval rows when estimating a dated injection run."""
    if cfg.study.mode != "dated":
        return rows, scores
    e = cfg.study
    t = table.read(Path(e.inputs.get("timeless_rows") or Path(e.inputs.timeless) / "rows.jsonl"), "rows", COLUMNS)
    return pd.concat([rows, t[t["split"] == "eval"]], ignore_index=True), scores


STAGES = {"plan": plan, "train": train, "evaluate": evaluate, "estimate": partial(estimate, module=sys.modules[__name__])}
