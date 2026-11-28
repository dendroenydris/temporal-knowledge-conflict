"""Answer class shares, held-out prediction, and saved label audits."""
import numpy as np
import pandas as pd

from src.core.answer.parse import toks
from src.reanalysis.answer_inputs import AnswerInputs
from src.reanalysis.value_support import FAR, W, scored_holders, tenure_distance
from src.reanalysis.models import auc_interval, grouped_scores, subject_mean
from src.reanalysis.tables import cells, estimate, read, write
from src.utils.formats import read_jsonl
from sklearn.metrics import cohen_kappa_score

from src.core.stats import wilson_interval, within_subject_slope

FEATURES = dict(category=str, history_accuracy=float, boundary=float, ts=float, gap=float, undated_gap=float,
                answer_key=str, answer_margin=float, verdict=str, second_verdict=str, code=str, distance_band=str,
                gold_stratum=str, contemporaneous=float, chance_uniform=float, chance_weighted_closed=float,
                chance_model_prior=float, excess_uniform=float, excess_weighted_closed=float,
                excess_model_prior=float, unsupported=float, coverage=int, inventory_size=int)


def class_cells(rows, by, categories):
    n = len(rows)
    for c in categories:
        k = int(rows.category.eq(c).sum())
        yield estimate(f"category/{c}", by, "share", k / n, n_units=rows.subject.nunique(), n_rows=n)


def predict(rows, by, models, *, B, seed, repeats, folds, include):
    for name, fields in models.items():
        data = rows.dropna(subset=list(set(include) | set(fields)))
        Y, subject = data.category.to_numpy(), data.subject.to_numpy()
        if len(set(Y)) < 2:
            continue
        X = data[list(fields)].to_numpy(float)
        predictions = list(grouped_scores(X, Y, subject, repeats=repeats, folds=folds, seed=seed + 1, c=1.))
        if not predictions:
            continue
        classes = predictions[0][0]
        bases = np.flatnonzero(classes == "correct")
        if not len(bases):
            continue
        base = bases[0]
        for i, cls in enumerate(classes):
            if i == base:
                continue
            selected = (Y == cls) | (Y == "correct")
            label = (Y[selected] == cls).astype(int)
            if min(label.sum(), len(label) - label.sum()) < 5:
                continue
            scores = [np.log(p[selected, i].clip(1e-15)) - np.log(p[selected, base].clip(1e-15))
                      for _, p in predictions]
            point, lo, hi = auc_interval(scores, label, subject[selected], B=B, seed=seed, population=subject)
            yield estimate(f"categories/{name}/{cls}", by, "auroc_cv", point, (lo, hi),
                           n_units=len(set(subject[selected])), n_rows=int(selected.sum()))


def label_audits(rows):
    frames = pd.concat([rows, rows.assign(form="pooled"), rows.assign(model="pooled", form="pooled")], ignore_index=True)
    for by, group in cells(frames, ("model", "form", "question")):
        repeated = group.dropna(subset=["verdict", "second_verdict"])
        if len(repeated) > 1:
            yield estimate("annotation_agreement", by, "kappa",
                           cohen_kappa_score(repeated.verdict, repeated.second_verdict), n_rows=len(repeated))
            yield estimate("annotation_agreement/exact", by, "share",
                           repeated.verdict.eq(repeated.second_verdict).mean(), n_rows=len(repeated))
        for key, labels in (("verdict", group.verdict), ("code", group.code)):
            labels = labels.dropna()
            if labels.empty:
                continue
            levels = {"all": labels}
            if key == "verdict":
                for field in ("distance_band", "stratum"):
                    levels.update({str(k): g.verdict.dropna() for k, g in group.groupby(field)})
            for level, part in levels.items():
                counts = {v: int(k) for v, k in part.value_counts().items()}
                if counts.keys() & {"dataset_right", "dataset_dates_off"}:
                    counts["holds"] = sum(counts.get(k, 0) for k in ("dataset_right", "dataset_dates_off"))
                if by["question"] == "wrong_period_labels":
                    counts["error"] = sum(counts.get(k, 0) for k in ("model_right", "both_valid_that_year"))
                if key == "code":
                    counts["related"] = sum(counts.get(k, 0) for k in ("A", "T", "B"))
                for value, k in counts.items():
                    yield estimate(f"{key}/{value}", dict(by, stratum=level), "share", k / len(part),
                                   wilson_interval(k, len(part)), n_rows=len(part))
                if key == "code" and level == "all":
                    for value, k in counts.items():
                        yield estimate(f"code_of_class/{value}", dict(by, stratum=level), "share", k / len(group),
                                       wilson_interval(k, len(group)), n_rows=len(group))


def audit_labels(inputs):
    fields = ["sample_id", "verdict", "second_verdict", "code"]
    labels = pd.DataFrame(read_jsonl(inputs.name_labels), columns=fields).set_index("sample_id")
    if not labels.index.is_unique:
        raise ValueError(f"Duplicate sample_id in {inputs.name_labels}")
    if inputs.label_sample:
        drawn = pd.DataFrame(read_jsonl(inputs.label_sample), columns=["sample_id"])
        labels = labels.loc[labels.index.intersection(drawn.sample_id)]
    parts = [key.split(":", 2) for key in labels.index]
    unresolved = labels.assign(model=[m for m, _, _ in parts], form=[f for _, f, _ in parts],
                               question="unresolved_name")

    keys = ["model", "state_id"]
    verdicts = pd.DataFrame(read_jsonl(inputs.period_labels), columns=keys + ["verdict"])
    if verdicts.duplicated(keys).any():
        raise ValueError(f"Duplicate model/state_id in {inputs.period_labels}")
    fields = ["stratum", "distance_band"]
    if inputs.audit:
        context = read(inputs.audit)
        context = context[context.question.eq("wrong_period_labels")].rename(columns={"unit": "state_id"})
        verdicts = verdicts.merge(context.reindex(columns=keys + fields), on=keys, validate="one_to_one")
    else:
        verdicts = verdicts.assign(stratum=None, distance_band=None)
    return pd.concat([unresolved, verdicts.assign(form="year_first", question="wrong_period_labels")],
                     ignore_index=True)


def two_forms(rows, forms):
    if not all(form in rows.form.unique() for form in forms):
        return []
    pair = rows.pivot(index=["subject", "history", "time"], columns="form", values="answer_key")
    pair = pair.dropna(subset=list(forms))
    if not len(pair):
        return []
    first = pair[forms[0]]
    changed = first.ne(pair[forms[1]])
    return [estimate("two_forms/disagree", {"model": rows.model.iloc[0], "form": "pooled"}, "share",
                     changed.mean(), n_units=pair.index.get_level_values("subject").nunique(), n_rows=len(pair))]


def time_errors(rows, metrics, *, B, seed):
    observed = rows[rows.question.eq("same_period")]
    pooled = observed.assign(form="pooled")
    for by, part in cells(pd.concat([observed, pooled])):
        for field in metrics:
            data = part.dropna(subset=[field])
            values = data.groupby("subject")[field].mean().to_dict()
            yield subject_mean(f"same_period/{field}", by, values, n_rows=len(data), B=B, seed=seed,
                               statistic="subject_mean")
    position = rows[rows.question.eq("position")]
    for by, part in cells(position.dropna(subset=["stratum"])):
        part = part.assign(outside=part.stratum.ne("inside"))
        paired = part.groupby(["subject", "outside"]).unsupported.mean().unstack().reindex(columns=[False, True])
        diff = (paired[True] - paired[False]).dropna()
        yield subject_mean("position/outside_minus_inside", by, diff.to_dict(),
                           n_rows=int(part.subject.isin(diff.index).sum()), B=B, seed=seed, statistic="subject_mean")
    if "gold_stratum" in rows:
        slope_rows = rows[rows.question.eq("year_slope")].dropna(subset=["time", "coverage", "inventory_size", "gold_stratum", "unsupported"])
        for by, part in cells(slope_rows):
            recs = [dict(subject_id=r["subject"], unresolved=float(r["unsupported"]), year=float(r["time"]),
                         cov=float(r["coverage"]), gn=float(r["gold_stratum"] == "gold-null"),
                         uo=float(r["gold_stratum"] == "U-only"), k=float(r["inventory_size"]))
                    for r in part.to_dict("records")]
            cols = ["year"] + [c for c in ("cov", "gn", "uo", "k") if len({r[c] for r in recs}) > 1]
            try:
                stat = within_subject_slope(recs, lambda e, cs=cols: tuple(e[c] for c in cs), B=B, seed=seed)
            except np.linalg.LinAlgError:
                continue
            yield estimate("position/year_slope", by, "slope", stat["estimate"], stat["ci"],
                           n_units=stat["n_subjects"], n_rows=stat["n_rows"])



CATEGORY = {**dict.fromkeys(("other_subject", "other_relation", "other_layer1"), "other_history_in_data"),
            **dict.fromkeys(("applicability_uncertain", "multi_candidate", "hedged_single", "refusal"),
                            "other_uncertain_refusal"),
            "correct": "correct", "unsupported_name": "name_not_in_data"}


def from_answers(answers):
    records = []
    for model in sorted({m for m, _ in answers.subject}):
        predictors = answers.predictors(model, far=FAR, window=W)
        if predictors is None:
            continue
        fit = predictors.fit
        by_history = {}
        for history, form in fit.states:
            by_history.setdefault(history, []).extend((y, s["cls"] == "correct")
                                                       for y, s in fit.states[history, form].items())
        for (history, form), states in fit.states.items():
            periods = fit.valid.get(history, {})
            native = answers.undated.get((model, history), {})
            pn = answers.full.get(native.get("row"), {}) if not native.get("missing") else {}
            for year, state in states.items():
                golds = state["G"]
                candidates = scored_holders(state, periods)
                if len(golds) != 1 or golds[0] not in candidates or len(candidates) < 2:
                    continue
                gold = golds[0]
                others = [q for q in candidates if q != gold]
                row = answers.dated[model, history, form][year]
                ids = state["endorsed"]
                category = CATEGORY.get(state["cls"])
                if state["cls"] == "wrong_period":
                    wrong = ids[0] if len(ids) == 1 else None
                    if not periods.get(wrong) or wrong == gold:
                        category = "other_uncertain_refusal"
                    else:
                        closest = min(abs(tenure_distance(periods[q], year)) for q in others)
                        category = ("wp_adjacent" if abs(tenure_distance(periods[wrong], year)) == closest
                                    else "wp_other_value")
                elsewhere = [c for y, c in by_history[history] if abs(y - year) > W]
                rivals = [pn[q] for q in pn if q != gold and q in periods]
                boundary = predictors.boundary_distance(history, state, year, others)
                records.append(dict(row, category=category,
                                    answer_key=ids[0] if len(ids) == 1 else "txt:" + " ".join(toks(row["text"] or "")),
                                    history_accuracy=float(np.mean(elsewhere)) if elsewhere else None,
                                    boundary=np.log(max(.5, boundary)),
                                    ts=predictors.time_specific(history, form, gold, year)[0],
                                    gap=predictors.gap(history, form, gold, year, candidates),
                                    undated_gap=pn[gold] - max(rivals) if gold in pn and rivals else None,
                                    answer_margin=state["scores"][gold] - max(state["scores"][q] for q in others)))
    columns = ["model", "form", "subject", "history", "time", "missing"]
    return pd.DataFrame.from_records(records) if records else pd.DataFrame(columns=columns)


def analyse(cfg, out):
    a = cfg.study
    rows = (read(a.inputs.rows) if a.inputs.rows else
            from_answers(AnswerInputs(a.inputs.answers, a.inputs.answer_scores)))
    for column in FEATURES:
        if column not in rows:
            rows[column] = None
    rows = rows[rows.missing.isna()]
    result = []
    for _, frame in cells(rows, ("model",)):
        result.extend(two_forms(frame[frame.form.isin(a.dated_forms)], a.dated_forms))
        for by, part in cells(pd.concat([frame, frame.assign(form="pooled")], ignore_index=True)):
            result.extend(class_cells(part, by, a.categories))
            result.extend(predict(part, by, a.models, B=a.B, seed=a.seed, repeats=a.repeats,
                                  folds=a.folds, include=a.complete))
    result.extend(label_audits(audit_labels(a.inputs)))
    if a.inputs.time_errors:
        result.extend(time_errors(read(a.inputs.time_errors), a.time_error_metrics, B=a.audit_B, seed=a.audit_seed))
    write(out, result)


STAGES = {"analyse": analyse}
