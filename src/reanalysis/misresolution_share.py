"""Conditional time-misresolution ceilings among observed wrong-period states."""
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd

from src.core.known import completed_answer, saved_answer
from src.core.stats import divide
from src.reanalysis.conflict_share import conflict_states, semantic_conflicts
from src.reanalysis.tables import analyse, read, sampled, subject_draws, subject_weights
from src.reanalysis.write_back import write_trials
from src.utils.formats import read_jsonl
from src.utils.hashing import seeded_int


def archived_treatments(paths, model, *, scan, push_arms):
    """Unpack generated treatments from the saved scan and repair archives."""
    for path in paths:
        for r in read_jsonl(path):
            for arm in r["arms"]:
                name = arm["arm"]
                treated = arm["family"] == "boundless_das" and (scan or not name.startswith("self"))
                if not scan and name in push_arms:
                    treated = True
                if treated and not arm.get("blocked"):
                    yield dict(model=model, history=r["history_id"], subject=r["subject_id"], time=r["year"],
                               form="year_last", role="treatment", text=arm.get("text"), done=arm.get("done"),
                               identities=arm.get("ids") or [], anchor_gold=r["gold"])


def composition(prompts, writes, *, default_form):
    key = ["model", "subject", "history", "time"]
    states = semantic_conflicts(prompts).rename(columns={"either": "confirmed"})
    states["covered"] = states.recovered.notna()
    states["decidable"] = states.gold.map(bool)
    states["never_produced"] = states.decidable & ~states.known
    states["unclassified"] = ~states.decidable
    lookup = {tuple(r[k] for k in [*key, "form"]): set(r["gold"]) for r in prompts.to_dict("records") if r["gold"]}
    hits = set()
    for r in writes:
        if r["role"] != "treatment" or r.get("question") not in (None, "base") or not r["text"] or not completed_answer(r):
            continue
        raw_form = r["form"] or default_form.get(r.get("config"))
        form = {"P0": "year_first", "P1": "year_last"}.get(raw_form, raw_form)
        seed = tuple(r[k] for k in key)
        ids = saved_answer(r)["identity_ids"]
        gold = lookup.get((*seed, form), ())
        if len(ids) == 1 and ids[0] in gold and (not r.get("anchor_gold") or r["anchor_gold"] in gold):
            hits.add(seed)
    states["write_hit"] = [s in hits for s in states[key].itertuples(index=False, name=None)]
    states["witness_permissive"] = states.known | (states.never_produced & (states.other_named | states.write_hit))
    states["allow_unclassified"] = states.known | states.unclassified
    return states


def recovery_draws(trials, W, subjects):
    return {cohort: subject_draws(g.groupby("subject")[["write_only"]].mean(), W, subjects)[:, 0]
            for cohort, g in trials.groupby("cohort")}


def margin_bins(pre, cuts):
    if not np.isfinite(cuts).all() or not np.all(np.diff(cuts) > 0):
        raise ValueError("margin_cuts must be finite and strictly increasing")
    return np.searchsorted(cuts, pre, side="right")


def margin_recovery(trials, cuts, W, subjects):
    """Standardize the induced bin means to the equal-subject native margin distribution."""
    frame = pd.DataFrame(trials) if len(trials) else pd.DataFrame(columns=["subject", "cohort", "pre", "write_only"])
    if not np.isfinite(frame.pre.to_numpy(float)).all():
        raise ValueError("margin reweighting requires finite pre-write scores for all paired trials")
    frame["bin"] = margin_bins(frame.pre, cuts)
    n, i = (frame[frame.cohort.eq(k)] for k in ("native", "induced"))
    groups = range(len(cuts) + 1)
    mass = pd.crosstab(n.subject, n.bin, normalize="index").reindex(columns=groups, fill_value=0.)
    p = subject_draws(mass, W, subjects)
    cells = [i[i.bin.eq(b)] for b in groups]
    s = np.column_stack([subject_draws(cell.groupby("subject")[["write_only"]].mean(), W, subjects)[:, 0]
                         for cell in cells])
    reweighted = np.where(p == 0, 0., p * s).sum(axis=1)
    return n, cells, p, s, reweighted


def origin_trials(path):
    if not Path(path).is_file():
        return []
    rows, scores = read(path), read(Path(path).with_name("scores.jsonl"), "scores")
    decodes = rows[["row", "unit", "stratum"]].merge(
        scores[scores.kind.eq("decode") & scores.candidate.eq("literal_fraction")][["row", "value"]], on="row")
    decoded = decodes.set_index("unit").to_dict("index")
    return [dict(r, **decoded.get(r["unit"], {})) for i in (False, True)
            for r in write_trials(rows, induced=i, scores=scores, origin=True) if np.isfinite(r["pre"])]


def origin_bound(pe, r, s_M, rho):
    s = s_M * rho
    return pe * np.where(np.isfinite(s) & np.isfinite(r),
                         np.where(s == 0, 1., np.minimum(1., divide(r, s))), np.nan)


def reweighted_calibration(result, trials, states, cuts, roster, model, *, origin=None, origin_status=None,
                           peer=None):
    with_origin = origin is not None or origin_status is not None
    seed = seeded_int(result.seed, model, digits=12) if with_origin else result.seed
    origin = () if origin is None else origin
    subjects, _, W = subject_weights([*roster, *states.subject, *(r["subject"] for r in chain(trials, origin))], result.B, seed)
    n, cells, p, s, reweighted = margin_recovery(trials, cuts, W, subjects)
    if result.out is not None:
        pd.concat([n, *cells]).rename(columns={"bin": "margin_bin"}).to_json(
            result.out / "reweighted_margin_trials.jsonl", orient="records", lines=True, double_precision=15)

    def record(name, draws, frame, *, pooled=False, reason=None, **by):
        units, count = (draws_payload["n"] + other["n"] if pooled else (frame.subject.nunique(), len(frame)))
        by = dict(model="pooled" if pooled else model, **by)
        row = sampled(name, by, "share", draws, n_units=int(units), n_rows=int(count), B=result.B, seed=result.seed)
        if row["estimate"] is None:
            row.update(lo=None, hi=None, reason=reason or "no eligible observations")
            result.extra = {"reason": str}
        result.rows.append(row)

    def support(native, induced, mass):
        gaps = [b for b, cell in enumerate(induced) if mass[0, b] > 0 and cell.empty]
        if native.empty:
            return "no eligible finite-scored native trials"
        if gaps:
            return f"no induced support in positive-native-mass bins {gaps}"

    margin_reason = support(n, cells, p)
    for b, cell in enumerate(cells):
        record("margin_reweight/native_weight", p[:, b], n[n.bin.eq(b)], margin_bin=b)
        record("margin_reweight/s_bin", s[:, b], cell, margin_bin=b)
    record("margin_reweight/s", reweighted, pd.concat(cells), reason=margin_reason)
    r = subject_draws(n.groupby("subject")[["write_only"]].mean(), W, subjects)[:, 0]
    raw = divide(r, reweighted, positive=True)
    record("margin_reweight/r", r, n)
    record("margin_reweight/ratio", raw, pd.concat(cells), reason=margin_reason or "standardized repair rate is zero")
    capped = np.where(np.isfinite(reweighted) & np.isfinite(r), np.where(reweighted > 0, np.minimum(1, raw), 1.), np.nan)
    other = None
    if with_origin:
        on, oc, op, os, so = margin_recovery(origin, cuts, W, subjects)
        oi, origin_frame = pd.concat(oc), pd.concat([on, *oc])
        sn = recovery_draws(on, W, subjects).get("native", np.full_like(so, np.nan))
        rho = divide(sn, so, positive=True)
        support_reason = support(on, oc, op)
        unavailable = origin_status if origin_status not in (None, "completed", "provided") else None
        rho_reason = unavailable or support_reason or ("standardized induced repair rate is zero" if so[0] == 0 else None)
        for b, cell in enumerate(oc):
            record("origin/native_weight", op[:, b], on[on.bin.eq(b)], reason=unavailable, margin_bin=b)
            record("origin/s_bin", os[:, b], cell, reason=unavailable, margin_bin=b)
        record("origin/s_N", sn, on, reason=unavailable or "no eligible finite-scored native trials")
        record("origin/s_o", so, oi, reason=unavailable or support_reason)
        record("origin/rho", rho, origin_frame, reason=rho_reason)
        for cohort, g in origin_frame.groupby("cohort"):
            d = subject_draws(g.groupby("subject")[["value"]].mean(), W, subjects)[:, 0]
            record("origin/literal_fraction", d, g, cohort=cohort)
        if not on.empty and not oi.empty:
            paired = origin_frame.pivot_table(index=["subject", "form", "stratum"], columns="cohort", values="write_only")
            paired = (paired.native - paired.induced).dropna().rename("difference").reset_index()
            record("origin/within_subject_form_span_difference",
                   subject_draws(paired.groupby("subject")[["difference"]].mean(), W, subjects)[:, 0], paired)
        draws_payload = {"s_N": sn, "s_o": so, "r": r, "s_M": reweighted,
                 "n": np.array([origin_frame.subject.nunique(), len(origin_frame)]),
                 "rho_reason": rho_reason or "", "margin_reason": margin_reason or "", "model": model}
        other = np.load(peer) if peer else None
        if other is not None:
            pooled = divide(sn + other["s_N"], so + other["s_o"], positive=True)
            pooled_reason = " | ".join(f"{m}: {reason}" for m, reason in
                                      ((model, rho_reason), (str(other["model"]), str(other["rho_reason"]))) if reason)
            record("origin/rho", pooled, origin_frame, pooled=True, reason=pooled_reason)
    for cohort, weighting, frame, stats in scenario_draws(states, [], result.B, result.seed, weights=(subjects, W),
                                                           include_empty=with_origin):
        by = dict(cohort=cohort, weighting=weighting)
        record("calibrated_margin_reweighted", stats["known"] * capped, frame, reason=margin_reason, **by)
        record("calibration_product_margin_reweighted", stats["known"] * raw, frame,
               reason=margin_reason or "standardized repair rate is zero", **by)

        if with_origin:
            pe = draws_payload[f"{cohort}/{weighting}"] = stats["known"]
            record("origin/bound", origin_bound(pe, r, reweighted, rho), frame,
                   reason=rho_reason or margin_reason or ("no eligible conflict states" if frame.empty else None), **by)
            if other is not None:
                bound = (origin_bound(pe, r, reweighted, pooled) +
                         origin_bound(other[f"{cohort}/{weighting}"], other["r"], other["s_M"], pooled)) / 2
                record("origin/bound", bound, frame, pooled=True,
                       reason=pooled_reason or margin_reason or str(other["margin_reason"]), **by)
    if result.out is not None and with_origin:
        np.savez(result.out / "origin_draws.npz", **draws_payload)
    if other is not None:
        other.close()


def scenario_draws(states, trials, B, seed, *, roster=(), weights=None, include_empty=False):
    if weights is None:
        subjects, _, W = subject_weights([*roster, *states.subject, *(r["subject"] for r in trials)], B, seed)
    else:
        subjects, W = weights
    calibration = {}
    if trials:
        estimates = recovery_draws(pd.DataFrame(trials), W, subjects)
        if set(estimates) == {"native", "induced"}:
            raw = divide(estimates["native"], estimates["induced"], positive=True)
            calibration = dict(calibrated=np.where(np.isfinite(raw), np.minimum(1, raw), 1.),
                               calibration_product=raw)
    fields = ["known", "never_produced", "unclassified", "witness_permissive", "allow_unclassified",
              "elicited", "confirmed", "covered"]
    for cohort, frame in (("all", states), ("decidable", states[states.decidable])):
        if frame.empty and not include_empty:
            continue
        by_sub = frame.groupby("subject")
        sums = by_sub[fields].sum().reindex(subjects, fill_value=0).to_numpy(float)
        ns = by_sub.size().reindex(subjects, fill_value=0).to_numpy(float)
        rates = dict(state=divide(W @ sums, (W @ ns)[:, None]),
                     subject=subject_draws(by_sub[fields].mean(), W, subjects))
        for weighting, d in rates.items():
            yield cohort, weighting, frame, dict(zip(fields, d.T)) | {k: v * d[:, 0] for k, v in calibration.items()}


def calibration_trials(inputs, *, scored=False, margin_only=False):
    paths = [(k, inputs[k], inputs.get(f"{k}_scores")) for k in ("native", "induced")
             if inputs[k] and Path(inputs[k]).is_file()]
    for k in ("induced_depths", "common_tail", "induced_margin"):
        if (archive := inputs.get(k)) and archive.rows:
            paths.append((k, archive.rows, archive.scores))
    paths = [p for p in paths if (p[0] == "induced_margin") == margin_only]
    if margin_only and (depths := inputs.get("induced_depths")) and depths.rows:
        paths.insert(0, ("induced_depths_block0", depths.rows, depths.scores))
    for source, path, scores in paths:
        if scored and not scores:
            raise ValueError(f"{source} requires full-string scores for margin estimates")
        rows = read(path)
        if source == "induced_depths":
            rows = rows[rows.induction_block.gt(0)]
        elif source == "induced_depths_block0":
            base = inputs.get("induced")
            old = set(read(base).unit) if base and Path(base).is_file() else set()
            rows = rows[rows.induction_block.eq(0) & ~rows.pair.isin(old)]
        for r in write_trials(rows, induced=source != "native", scores=read(scores, "scores") if scores else None):
            yield dict(r, source=source)


def margin_estimates(result, trials, cuts):
    margin_bins([], cuts)
    trials = pd.DataFrame(trials)
    if trials.empty:
        return
    trials["repair"] = trials.source.map({"native": "native", "induced": "full_band",
                                        "induced_depths": "full_band", "common_tail": "common_tail"})
    trials["pre"] = trials.get("pre", pd.Series(np.nan, index=trials.index)).astype(float)
    scored = np.isfinite(trials.pre)
    trials["margin_bin"] = pd.Series(pd.NA, index=trials.index, dtype="Int64")
    trials.loc[scored, "margin_bin"] = margin_bins(trials.loc[scored, "pre"], cuts)
    trials.to_json(result.out / "margin_trials.jsonl", orient="records", lines=True, double_precision=15)
    model = trials.model.iloc[0]
    subjects, _, W = subject_weights(trials.subject, result.B, result.seed)

    def record(name, by, draws, frame, statistic="mean"):
        if np.isfinite(draws[0]):
            row = sampled(name, dict(model=model, **by), statistic, draws,
                          n_units=frame.subject.nunique(), n_rows=len(frame), B=result.B, seed=result.seed)
            result.rows.append(row)

    fields = ["write_only", "net"]
    for (repair, bin_), frame in trials.groupby(["repair", "margin_bin"]):
        draws = subject_draws(frame.groupby("subject")[fields].mean(), W, subjects)
        for name, d in zip(fields, draws.T):
            record(f"margin/{name}", dict(repair=repair, margin_bin=int(bin_)), d, frame)

    full = trials[trials.repair.ne("common_tail")]
    native, induced = (full[full.cohort.eq(k)] for k in ("native", "induced"))
    if native.empty or induced.empty:
        return
    subjects, _, W = subject_weights(full.subject, result.B, result.seed)
    supports = {"all": induced}
    margins = native.pre.dropna()
    if not margins.empty:
        for name, q in (("native_range", [0, 1]), ("native_central_90", [.05, .95])):
            supports[name] = induced[induced.pre.between(*margins.quantile(q))]
    for support, frame in supports.items():
        draws = recovery_draws(pd.concat([native, frame]), W, subjects)
        by = dict(support=support)
        record("calibration/native", by, draws["native"], native)
        if not frame.empty:
            record("calibration/induced", by, draws["induced"], frame)
            record("calibration/ratio", by, divide(draws["native"], draws["induced"], positive=True), frame, "ratio")


@analyse
def analyse(cfg, result):
    a = cfg.study
    model = cfg.model.name
    rows = read(a.inputs.rows)
    rows = rows[rows.model.eq(model)]
    writes = [read(p) for p in a.inputs.writes if Path(p).is_file()] + [read(p) for p in a.inputs.additional_writes]
    own = [r[r.model.eq(model) & r.own_time.eq(True)] for r in writes if "own_time" in r]
    native_and_own = pd.concat([rows, *own], ignore_index=True).where(lambda r: r.notna(), None)
    prompts = conflict_states(native_and_own, a.forms, tier=a.applicability, include_unannotated=True)
    records = (r for frame in [rows, *writes] for r in frame[frame.model.eq(model)].to_dict("records"))
    states = composition(prompts, chain(records,
                         archived_treatments(a.inputs.scan_archive, model, scan=True, push_arms=()),
                         archived_treatments(a.inputs.repair_archive, model, scan=False, push_arms=a.push_arms)),
                         default_form=a.default_form)
    cuts = a.get("margin_cuts")
    trials = [r for r in calibration_trials(a.inputs, scored=cuts is not None) if r["model"] == model]
    full = [r for r in trials if r["source"] != "common_tail"]
    if {r["cohort"] for r in full} != {"native", "induced"}:
        full = []
    if cuts is not None:
        margin_estimates(result, trials, cuts)
    roster = rows[rows.role.eq("native") & rows.study.eq("answers") & rows.form.isin(a.forms) &
                  rows.time.notna()].subject if a.get("scenario_annual_roster") else ()
    for cohort, weighting, frame, stats in scenario_draws(states, full, a.B, a.seed, roster=roster):
        for key, d in stats.items():
            if np.isfinite(d[0]):
                row = sampled("class_composition" if key == "known" else key, dict(model=model, cohort=cohort, weighting=weighting),
                              "share", d, n_units=frame.subject.nunique(), n_rows=len(frame), B=a.B, seed=a.seed)
                result.rows.append(row)
    if a.get("margin_reweight"):
        if cuts is None:
            raise ValueError("margin_reweight requires margin_cuts")
        extra = [r for r in calibration_trials(a.inputs, scored=True, margin_only=True) if r["model"] == model]
        path = a.inputs.get("origin")
        status = a.inputs.get("origin_status")
        if path and status is None:
            status = "provided" if Path(path).is_file() else "origin rows missing"
        origin = origin_trials(path) if path and status in ("completed", "provided") else None
        reweighted_calibration(result, [r for r in trials if r["source"] != "common_tail"] + extra, states, cuts, roster, model,
                               origin=origin, origin_status=status, peer=a.inputs.get("origin_peer"))


STAGES = {"analyse": analyse}
