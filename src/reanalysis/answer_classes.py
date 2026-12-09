"""Answer class shares, held-out prediction, temporal errors, and label audits."""
import re

import numpy as np
import pandas as pd

from src.core.answer.parse import toks
from src.core import table
from src.data.history import read_support
from src.reanalysis.answer_inputs import AnswerInputs
from src.reanalysis.value_support import FAR, W, scored_holders, tenure_distance
from src.reanalysis.models import auc_interval, binary_cv, grouped_scores, interval, subject_mean
from src.reanalysis.tables import analyse, cells, config, read
from src.reanalysis.time_errors import COLUMNS as TIME_ERROR_COLUMNS, time_error_rows
from src.utils.formats import read_jsonl
from sklearn.metrics import cohen_kappa_score

from src.core.stats import estimate_row, wilson_interval, within_subject_slope

FEATURES = dict(category=str, history_accuracy=float, boundary=float, ts=float, gap=float, undated_gap=float,
                answer_key=str, holder_scores=dict, answer_margin=float, verdict=str, second_verdict=str,
                code=str, distance_band=str, **TIME_ERROR_COLUMNS)


def class_cells(rows, by, categories):
    n = len(rows)
    for c in categories:
        k = int(rows.category.eq(c).sum())
        yield estimate_row(f"category/{c}", by, "share", k / n, n_units=rows.subject.nunique(), n_rows=n)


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
            yield estimate_row(f"categories/{name}/{cls}", by, "auroc_cv", point, (lo, hi),
                           n_units=len(set(subject[selected])), n_rows=int(selected.sum()))


def label_audits(rows):
    frames = pd.concat([rows, rows.assign(form="pooled"), rows.assign(model="pooled", form="pooled")], ignore_index=True)
    for by, group in cells(frames, ("model", "form", "question")):
        repeated = group.dropna(subset=["verdict", "second_verdict"])
        if len(repeated) > 1:
            yield estimate_row("annotation_agreement", by, "kappa",
                           cohen_kappa_score(repeated.verdict, repeated.second_verdict), n_rows=len(repeated))
            yield estimate_row("annotation_agreement/exact", by, "share",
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
                    yield estimate_row(f"{key}/{value}", dict(by, stratum=level), "share", k / len(part),
                                   wilson_interval(k, len(part)), n_rows=len(part))
                if key == "code" and level == "all":
                    for value, k in counts.items():
                        yield estimate_row(f"code_of_class/{value}", dict(by, stratum=level), "share", k / len(group),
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


def two_forms(rows, forms, *, in_history, complete, B, seed, repeats, folds):
    by = {"model": rows.model.iloc[0], "form": "pooled"}
    keys = ["subject", "history", "time"]
    fields = ["answer_key", "category", "holder_scores", *complete]
    a, b = [rows.loc[rows.form.eq(form), keys + fields] for form in forms]
    pairs = (a.merge(b, on=keys, suffixes=("_a", "_b"), validate="one_to_one")
             .dropna(subset=["answer_key_a", "answer_key_b"]))
    if pairs.empty:
        return
    pairs["changed"] = pairs.answer_key_a.ne(pairs.answer_key_b)
    def holder_margin(a, b, answer_a, answer_b):
        common = a.keys() & b.keys()
        if len(common) >= 2 and answer_a in a and answer_b in b:
            first, second = sorted(((a[q] + b[q]) / 2 for q in common), reverse=True)[:2]
            return first - second

    have_scores = pairs.holder_scores_a.map(lambda v: isinstance(v, dict)) & pairs.holder_scores_b.map(
        lambda v: isinstance(v, dict))
    pairs["margin"] = [holder_margin(a, b, qa, qb) if have else None
                       for a, b, qa, qb, have in zip(pairs.holder_scores_a, pairs.holder_scores_b,
                                                      pairs.answer_key_a, pairs.answer_key_b, have_scores)]
    in_both = pairs.category_a.isin(in_history) & pairs.category_b.isin(in_history)
    for name, part in (("disagree", pairs), ("in_history", pairs[in_both & (~have_scores | pairs.margin.notna())])):
        yield estimate_row(f"two_forms/{name}", by, "share", part.changed.mean(),
                       n_units=part.subject.nunique(), n_rows=len(part), count=int(part.changed.sum()))
    valid = pairs.margin.notna()
    for field, either in complete.items():
        valid &= pairs[field + "_a"].notna() | (either & pairs[field + "_b"].notna())
    projected = pairs[valid]
    if not projected.empty:
        subject = projected.subject.to_numpy()
        point, lo, hi = interval(binary_cv(projected[["margin"]].to_numpy(float), projected.changed.to_numpy(),
                                          subject, B=B, seed=seed, repeats=repeats, folds=folds))
        yield estimate_row("two_forms/holder_margin", by, "auroc_cv", point, (lo, hi),
                       n_units=projected.subject.nunique(), n_rows=len(projected))


def nonanswers(rows, opts):
    rows = rows[rows.form.isin(opts.forms) & rows.time.notna()]
    gate = re.compile(opts.sentence, re.I)
    subtypes = {name: re.compile(pattern, re.I) for name, pattern in opts.patterns.items()}
    for by, part in cells(rows, ("model",)):
        field = "presentation_class" if "presentation_class" in part else "relation"
        known = part.loc[part[field].eq("correct"), "history"]

        def classify(text):
            text = text or ""
            if (len(text.split()) >= opts.min_words or text.strip().lower() in opts.short) and gate.search(text):
                return next((name for name, pattern in subtypes.items() if pattern.search(text)), "sentence")
        labels = part.text.map(classify)
        for group, selected in {"all": part.time.notna(), "known": part.history.isin(known),
                                "late": part.time.astype(int).ge(opts.late_from)}.items():
            for kind in [*subtypes, "sentence"]:
                n, k = int(selected.sum()), int((selected & labels.eq(kind)).sum())
                if n:
                    yield estimate_row(f"nonanswer/{kind}", dict(by, group=group), "share", k / n,
                                   n_units=part.loc[selected, "subject"].nunique(), n_rows=n, count=k)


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
            yield estimate_row("position/year_slope", by, "slope", stat["estimate"], stat["ci"],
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
                                    ts=predictors.time_specific(history, form, gold, year),
                                    gap=predictors.gap(history, form, gold, year, candidates),
                                    undated_gap=pn[gold] - max(rivals) if gold in pn and rivals else None,
                                    holder_scores={q: state["scores"][q] for q in candidates},
                                    answer_margin=state["scores"][gold] - max(state["scores"][q] for q in others)))
    columns = ["model", "form", "subject", "history", "time", "missing"]
    return pd.DataFrame.from_records(records) if records else pd.DataFrame(columns=columns)


@analyse
def analyse(cfg, result):
    a, out = cfg.study, result.out
    native = None if a.inputs.rows else AnswerInputs(a.inputs.answers, a.inputs.answer_scores,
                                                    outcomes=a.inputs.get("outcomes"))
    rows = read(a.inputs.rows) if native is None else from_answers(native)
    for column in FEATURES:
        if column not in rows:
            rows[column] = None
    rows = rows[rows.missing.isna()]
    rows[["model", "form", "unit", "subject", "history", "time", "arm", "category"]].to_json(
        out / "class_rows.jsonl", orient="records", lines=True)
    result.extra = dict(count=int)
    for _, frame in cells(rows, ("model",)):
        result.rows.extend(two_forms(frame, a.dated_forms, in_history=a.in_history, complete=a.margin_complete,
                                B=a.B, seed=a.seed, repeats=a.repeats, folds=a.folds))
        for by, part in cells(pd.concat([frame, frame.assign(form="pooled")], ignore_index=True)):
            result.rows.extend(class_cells(part, by, a.categories))
            result.rows.extend(predict(part, by, a.models, B=a.B, seed=a.seed, repeats=a.repeats,
                                  folds=a.folds, include=a.complete))
    result.add(rows, config(a.category_estimands), keep_units=False)
    raw = read(a.inputs.nonanswers) if a.inputs.nonanswers else pd.DataFrame(native.annual) if native else None
    if raw is not None and not raw.empty:
        result.rows.extend(nonanswers(raw, a.nonanswers))
    result.rows.extend(label_audits(audit_labels(a.inputs)))
    if a.inputs.time_errors:
        temporal = read(a.inputs.time_errors)
    elif a.inputs.timelines:
        answers = native.annual if native else read(a.inputs.answers).to_dict("records")
        records = list(time_error_rows(answers, read_support(a.inputs.timelines), a.dated_forms))
        table.write(out / "time_error_rows.jsonl", records, "rows", TIME_ERROR_COLUMNS)
        temporal = pd.DataFrame.from_records(records, columns=[*table.ROWS, *TIME_ERROR_COLUMNS])
    else:
        temporal = None
    if temporal is not None:
        result.rows.extend(time_errors(temporal, a.time_error_metrics, B=a.audit_B, seed=a.audit_seed))


STAGES = {"analyse": analyse}
