"""Align requested-time writes to their controls and compare errors on common support."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.core.outcomes import hit, margin
from src.methods.controls import TOLERANCE
from src.reanalysis.tables import analyse, config, read, sampled, subject_draws, subject_weights


def write_trials(rows, *, induced, scores=None, origin=False):
    rows = rows.copy()
    if origin:
        rows = rows[rows.margin_stratum.eq("origin_I" if induced else "origin_N")]
    if induced:
        base, write_arm, control, wrong = "induced", "repair", "repair~dose", "alternate"
        arms = [base, write_arm, control, "sham"]
    else:
        base, write_arm, control, wrong = "native", "same_time@band", "same_time@band~dose", "wp"
        if origin:
            wrong = "alternate"
        else:
            rows = rows[rows.host_kind.eq("wrong_period_known") &
                        (rows.arm.eq(base) | rows.source_unit.eq("a"))]
        arms = [base, write_arm, control]
    rows = rows[rows.arm.isin(arms)].copy()
    rows["hit"] = hit(rows, None, "gold")
    if scores is not None:
        rows["margin"] = margin(rows, scores, "gold", wrong)
    keys = ["model", "form", "unit", "subject", "history", "time"]
    if induced:
        keys += [k for k in ("variant", "induction_block", "induction_operator", "margin_stratum") if k in rows]
    for key, group in rows.groupby(keys, sort=False, dropna=False):
        a = group.set_index("arm")
        if not set(arms) <= set(a.index) or a.loc[[base, write_arm, control], "missing"].notna().any():
            continue
        if induced:
            if a.at["sham", "hit"] != 1 or a.at[base, "identity"] != a.at[base, "labels"][wrong]:
                continue
        if origin and (not a.loc[arms, "done"].eq(True).all() or a.at[base, "identity"] != a.at[base, "labels"][wrong]):
            continue
        if induced or origin:
            c = a.loc[control]
            if not ((c["match_error"] is not None and c["match_error"] <= TOLERANCE)
                    or c["write_target"] == c["write_norm"] == 0):
                continue
        w, c = (int(a.at[arm, "hit"]) for arm in (write_arm, control))
        result = dict(zip(keys, key), cohort="induced" if induced else "native",
                      write_only=w * (1 - c), net=w - c, write=w, control=c)
        if scores is not None:
            result.update(pre=a.at[base, "margin"], gain=a.at[write_arm, "margin"] - a.at[control, "margin"],
                          removed=a.at["sham", "margin"] - a.at[base, "margin"] if induced else None)
        yield result


def match_cells(rows, *, min_subjects, margin_caliper):
    for by, group in rows.groupby(["model", "boundary", "margin_bin"], sort=True):
        i, n = (group[group.cohort.eq(c)] for c in ("induced", "native"))
        if margin_caliper is not None and len(i) and len(n):
            dist = np.abs(i.pre.to_numpy()[:, None] - n.pre.to_numpy())
            i, n = i[dist.min(axis=1) <= margin_caliper], n[dist.min(axis=0) <= margin_caliper]
        if min(i.subject.nunique(), n.subject.nunique()) >= min_subjects:
            yield by, (i, n)


def standardize(pairs, by, *, B, seed, fields):
    """Average available cohort means within each cell under fixed induced subject-count weights."""
    subjects, _, W = subject_weights([s for pair in pairs for r in pair for s in r.subject], B, seed)
    sizes = [i.subject.nunique() for i, _ in pairs]
    draws = sum(size * np.stack([subject_draws(r.groupby("subject")[fields].mean(), W, subjects) for r in pair])
                for size, pair in zip(sizes, pairs)) / sum(sizes)
    for name, samples in zip(("induced", "native", "difference"), [*draws, draws[0] - draws[1]]):
        counts = pairs if name == "difference" else [(p[name == "native"],) for p in pairs]
        for field, d in zip(fields, samples.T):
            if np.isfinite(d[0]):
                yield sampled(f"matched/{field}", dict(by, cohort=name), "standardized_mean", d, n_units=len({s for p in counts for r in p for s in r.subject}),
                                   n_rows=sum(len(r) for p in counts for r in p), B=B, seed=seed)


@analyse
def analyse(cfg, result):
    a = cfg.study
    if cfg.model.name not in a.models:
        raise ValueError(f"no calibration data for {cfg.model.name}")
    rows = []
    for model in (a.models if a.pool_models else [cfg.model.name]):
        paths = {k: a.inputs[k][model] for k in ("native", "induced", "outcomes")}
        for cohort in ("native", "induced"):
            p = Path(paths[cohort])
            rows.extend(r for r in write_trials(read(p), induced=cohort == "induced",
                                                scores=read(a.inputs[f"{cohort}_scores"][model], "scores"))
                        if r["model"] == model)
        labels = read(paths["outcomes"])
        labels = labels[labels.model.eq(model) & labels.form.eq("year_last") & labels.role.eq("native") &
                        labels.time.notna() & ~labels.get("state_kind", labels.role).eq("planning")]
        distance = labels.set_index(["history", "time"])["handover_distance"]
        for r in rows:
            if r["model"] == model:
                r["boundary"] = distance.get((r["history"], r["time"]))
    if not rows:
        return
    trials = pd.DataFrame(rows)
    result.add(trials, config(a.estimands))
    eligible = trials[trials.pre.le(0) & trials.boundary.notna()].copy()
    eligible["margin_bin"] = np.searchsorted(a.margin_cuts, eligible.pre.to_numpy(float), side="right")
    for mode, caliper in a.margin_match.items():
        pairs = list(match_cells(eligible, min_subjects=a.min_subjects, margin_caliper=caliper))
        for model in [*eligible.model.unique(), "pooled"]:
            selected = [p for by, p in pairs if model in (by[0], "pooled")]
            if selected:
                result.rows.extend(standardize(selected, dict(model=model, match=mode), B=a.B,
                                       seed=a.seed, fields=list(a.endpoints)))


STAGES = {"analyse": analyse}
