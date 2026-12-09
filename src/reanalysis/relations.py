"""Property-level answer and support estimates, with non-person values described separately."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.core.stats import estimate_row, rank_auroc
from src.reanalysis.conflict_share import conflict_states, semantic_conflicts
from src.reanalysis.models import auc_interval, grouped_scores
from src.reanalysis.support import support_scored_answer
from src.reanalysis.tables import analyse, config, read


def relation_groups(rows, person):
    prop = rows.history.str.rsplit("_", n=1).str[-1]
    mask = prop.isin(person)
    return pd.concat([rows.assign(property="all"), rows[mask].assign(property="person_role"),
                      rows[mask].assign(property=prop[mask]), rows[~mask].assign(property="non_person")],
                     ignore_index=True)


def joint_by_relation(rows, person, models, strata, *, B, seed, repeats, folds):
    data = rows[support_scored_answer(rows)].dropna(subset=["ts", "gap", "boundary"]).copy()
    data["boundary"] = np.log(data.boundary.astype(float).clip(lower=.5))
    for model, frame in data.groupby("model", sort=False):
        for label, known in {"all": None, **strata}.items():
            col = "same_form_known" if "same_form_known" in frame and frame.same_form_known.notna().any() else "known"
            cohort = frame if label == "all" else frame[frame.correct.eq(True) | frame[col].eq(known)]
            y, s = cohort.wrong_period.to_numpy(int), cohort.subject.to_numpy()
            if np.unique(y).size < 2:
                continue
            tags = relation_groups(cohort.assign(index=np.arange(len(cohort))), person)
            for name, fields in models.items():
                if name != "ts+gap+bd" and label == "all":
                    continue
                scores = [p[:, 1] for _, p in grouped_scores(cohort[list(fields)].to_numpy(float), y, s,
                                                           seed=seed + 1, repeats=repeats, folds=folds)]
                if not scores:
                    continue
                for prop, group in tags.groupby("property", sort=False):
                    i = group["index"].to_numpy()
                    if np.unique(y[i]).size < 2:
                        point = lo = hi = None
                    elif prop == "non_person" or len(set(s[i])) == 1:
                        point, lo, hi = np.mean([rank_auroc(p[i], y[i]) for p in scores]), None, None
                    else:
                        point, lo, hi = auc_interval([p[i] for p in scores], y[i], s[i], B=B, seed=seed)
                    yield estimate_row(f"joint/{label}/{name}", dict(model=model, property=prop), "auroc_cv",
                                       point, (lo, hi), n_units=len(set(s[i])), n_rows=len(i), unit="subject",
                                       B=B, seed=seed)


@analyse
def analyse(cfg, result):
    a = cfg.study
    model = cfg.model.name

    def data(name):
        r = read(a.inputs[name])
        return r[r.model.eq(model)]

    def emit(rows, specs, seed):
        if rows.empty:
            return
        start = len(result.rows)
        result.add(relation_groups(rows, a.person_properties),
                   [dict(s, by=["model", "property"]) for s in specs], seed=seed)
        for r in result.rows[start:]:
            if r["by"]["property"] == "non_person":
                r.update(lo=None, hi=None)


    class_config = OmegaConf.load(a.inputs.class_estimands)
    emit(data("classes").loc[lambda r: r.missing.isna()], config(class_config.category_estimands), a.seed)
    conflict_config = OmegaConf.load(a.inputs.conflict_estimands)
    conflicts = data("conflicts")
    if "elicited" not in conflicts:
        conflicts = conflict_states(conflicts, conflict_config.dated_forms, tier=conflict_config.applicability,
                                    include_unannotated=True)
    states = semantic_conflicts(conflicts)
    states["decidable"] = states.gold.map(bool)
    states["tested"] = states.recovered.notna()
    specifications = config(conflict_config.estimands)
    emit(states, [dict(specifications[0], name="decidable", value="column:decidable")], conflict_config.seed)
    emit(states[states.decidable], specifications + [dict(specifications[0], name="tested", value="column:tested")],
         conflict_config.seed)
    for label, known in (("produced_elsewhere", True), ("never_produced", False)):
        emit(states[states.decidable & states.known.eq(known)], [dict(specifications[-1], name=f"either/{label}")],
             conflict_config.seed)
    c = OmegaConf.load(a.inputs.support_estimands)
    for source, specs in (("support", c.state_estimands), ("pairs", c.pair_estimands)):
        r = data(source)
        if source == "support":
            for col in ("undated_margin", "adjusted_undated_margin"):
                if col not in r:
                    r = r.assign(**{col: None})
        emit(r, [s for s in config(specs) if s["name"] in a.endpoints], c.seed)
    joint = data("joint") if a.inputs.joint else data("support")
    result.rows.extend(joint_by_relation(joint, a.person_properties, {k: c.models[k] for k in ("ts+gap+bd", "bd")},
                                   config(c.joint_strata), B=a.B, seed=c.joint_seed, repeats=c.repeats, folds=c.folds))


STAGES = {"analyse": analyse}
