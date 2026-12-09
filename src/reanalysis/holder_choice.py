"""Dated wrong-holder and undated default-holder choice sets."""
from collections import Counter, defaultdict
from math import log1p
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler

from src.core import table
from src.core.known import applicability, completed_answer
from src.reanalysis.answer_inputs import AnswerInputs
from src.reanalysis.value_support import FAR, W, SupportFit, tenure_distance
from src.reanalysis.context_support import rates, summarize, weights
from src.reanalysis.models import subject_splits
from src.reanalysis.tables import analyse, cells, config, read
from src.core.stats import (
    bootstrap_ci,
    estimate_row,
    percentile_boot,
    percentile_interval,
)
from src.study.runner import run_info
from src.utils.formats import read_jsonl

CHOICE = dict(nearest=bool, adjacent=bool, strongest=bool, default=bool, chosen=bool,
              log1p_distance=float, log1p_pageviews=float, tenure_years=int, is_latest_holder=bool,
              statement_mentions=float, log1p_page_length=float, alpha=float, ts_recent=float,
              longest=bool, unlinked=bool, alpha_missing=bool, ts_missing=bool, pageviews=float, domain=str)


CHOICE_SUMMARY = {"one_year_away": bool, "time_predicted": bool, "strongest": bool, "default": bool,
                  "competitors": int, "chance": float}


def named_value_rows(answers, fit, model, forms, witness_form):
    """One row per wrong-period answer with a scoreable singleton valid value and competitor set."""
    eligible, known = [], set()
    for (h, form), years in fit.states.items():
        if form not in forms:
            continue
        periods = fit.valid.get(h, {})
        for year, st in years.items():
            if len(st["G"]) != 1 or st["cls"] not in ("correct", "wrong_period") or len(st["endorsed"]) != 1:
                continue
            gold, named = st["G"][0], st["endorsed"][0]
            strengths = {q: v for q in st["scores"] if q in periods and periods[q]
                         and (v := fit.time_independent_support((h, form, q), exclude_year=year, window=W)) is not None}
            if gold not in strengths or len(strengths) < 2:
                continue
            others = {q: v for q, v in strengths.items() if q != gold}
            if st["cls"] == "correct" and form == witness_form and gold == named:
                known.add((h, gold))
            elif st["cls"] == "wrong_period" and named != gold and named in periods:
                if distance := abs(tenure_distance(periods[named], year)):
                    eligible.append((h, form, year, gold, named, distance, others))
    for h, form, year, gold, named, distance, others in eligible:
        subject, periods = fit.subject[h], fit.valid[h]
        fold = fit.fold_of[subject]
        time_pick = max(others, key=lambda q: (fit.kernel_at(h, q, year, fold), -abs(tenure_distance(periods[q], year))))
        d = answers.undated.get((model, h), {})
        default = d.get("identity") if completed_answer(d) else None
        row = answers.dated[model, h, form][year]
        yield dict(study="reanalysis", config="holder_choice", model=model, unit=row["unit"], subject=subject, history=h,
                   arm="wrong_period", role="native", form=form, time=year, identity=named, labels={"gold": gold},
                   stratum="known" if (h, gold) in known else "not_elicited", one_year_away=distance == 1,
                   time_predicted=named == time_pick, strongest=named == max(others, key=others.get),
                   default=named == default if default in periods and default != gold else None,
                   competitors=len(others), chance=1.0 / len(others))


def fit_choice(X, available, chosen, W, ridge, start=None):
    """Profile out the choice-set intercept, allowing multiplicities in the cluster bootstrap."""
    def objective(beta):
        utilities = np.where(available, X @ beta, -np.inf)
        normalizer = logsumexp(utilities, axis=1)
        prob = np.exp(utilities - normalizer[:, None])
        ll = normalizer - utilities[chosen]
        grad = (np.einsum("ij,ijk->ik", prob, X) - X[chosen]).T @ W
        return W @ ll + ridge * (beta @ beta) / 2, grad + ridge * beta

    if start is None:
        start = np.zeros(X.shape[-1])
    return minimize(objective, start, jac=True, method="L-BFGS-B",
                    options={"ftol": 1e-14, "gtol": 1e-8, "maxiter": 250}).x


def choice_arrays(rows, features, *, standardized):
    grouped = [d for _, d in rows.groupby("unit", sort=False)
               if len(d) >= 2 and d.chosen.eq(True).sum() == 1 and d[features].notna().to_numpy().all()]
    if not grouped:
        return None
    lengths = [len(d) for d in grouped]
    X = np.zeros((len(grouped), max(lengths), len(features)))
    available = np.arange(max(lengths))[None, :] < np.array(lengths)[:, None]
    values = np.concatenate([d[features].to_numpy(float) for d in grouped])
    X[available] = StandardScaler().fit_transform(values) if standardized else values
    chosen = np.array([np.where(d.chosen.eq(True))[0][0] for d in grouped])
    samples = pd.DataFrame(dict(subject=[d.subject.iloc[0] for d in grouped]))
    return X, available, chosen, samples


def conditional(rows, predictors, *, B, seed, ridge, standardized=False, cross_validate=False):
    packed = choice_arrays(rows, predictors, standardized=standardized)
    if packed is None:
        return []
    X, mask, chosen, samples = packed
    W = weights(samples.subject, B, seed)
    index = np.arange(len(chosen)), chosen
    beta = fit_choice(X, mask, index, W[0], ridge)
    draws = np.vstack([beta, *[fit_choice(X, mask, index, w, ridge, beta) for w in W[1:]]])
    results = [(name, "conditional_logit", draws[:, i]) for i, name in enumerate(predictors)]
    if cross_validate and samples.subject.nunique() > 1:
        hits = np.zeros(len(chosen))
        for part in subject_splits(samples.subject, repeats=5, folds=5, seed=seed + 1):
            for fold in np.unique(part):
                train, test = part != fold, part == fold
                idx = np.arange(train.sum()), chosen[train]
                coeff = fit_choice(X[train], mask[train], idx, np.ones(train.sum()), ridge)
                u = np.where(mask[test], X[test] @ coeff, -np.inf)
                ties = u >= u.max(axis=1, keepdims=True) - 1e-12
                hits[test] += ties[np.arange(test.sum()), chosen[test]] / ties.sum(axis=1) / 5
        results.append(("cv_top1", "choice_accuracy", rates(hits, W)))
        results.append(("cv_uniform", "choice_accuracy", rates(1 / mask.sum(1), W)))
        first = fit_choice(X[:, :, :1], mask, index, W[0], ridge)[0]
        u0 = np.where(mask, X[:, :, 0] * np.sign(first), -np.inf)
        ties0 = u0 >= u0.max(axis=1, keepdims=True) - 1e-12
        single = ties0[np.arange(len(chosen)), chosen] / ties0.sum(axis=1)
        results.append((f"single_attr_{predictors[0]}", "choice_accuracy", rates(single, W)))
    return [(name, statistic, values, samples) for name, statistic, values in results]


def describe(rows, measures, *, B, seed):
    chosen = rows[rows.chosen.eq(True)]
    for field in measures:
        data = chosen.dropna(subset=[field])
        if not len(data):
            continue
        W = weights(data.subject, B, seed)
        y = data[field].to_numpy(float)
        yield field, "choice_share", rates(y, W), data
        chance = rows.groupby("unit")[field].mean().astype(float)
        yield f"{field}_excess", "share_difference", rates(y - data.unit.map(chance).to_numpy(float), W), data


def census_preference(rows, by, *, B, seed):
    groups = rows.groupby(["subject", "history", "unit"], sort=False)
    records = groups.agg(latest_chance=("is_latest_holder", "mean"), longest_chance=("longest", "mean"),
                         historical=("chosen", "any"), unlinked=("unlinked", "first"))
    chosen = rows[rows.chosen.eq(True)].set_index(["subject", "history", "unit"])
    for name, field in (("latest", "is_latest_holder"), ("longest", "longest")):
        records[name] = chosen[field]
        records[f"{name}_excess"] = records[name] - records[f"{name}_chance"]
    records["not_historical"] = 1 - records["historical"].astype(float)
    for name in ("latest", "latest_excess", "longest", "longest_excess", "unlinked", "not_historical"):
        eligible = records[name].dropna()
        subjects = eligible.groupby(["subject", "history"]).mean().groupby("subject").mean()
        r = bootstrap_ci(subjects.to_numpy(float), B=B, seed=seed)
        yield estimate_row(f"census/{name}", by, "subject_mean", r["estimate"], r["ci"],
                       n_units=len(subjects), n_rows=len(eligible))
    if "pageviews" in rows and rows.pageviews.notna().any():
        records["pageviews"] = groups["pageviews"].first()
        records["latest_all"] = records["latest"].fillna(0.0)
        by_sub = records.dropna(subset=["pageviews"]).groupby(["subject", "history"])[["pageviews", "latest_all"]].mean()
        by_sub = by_sub.groupby("subject").mean()
        x, y = by_sub["pageviews"].to_numpy(float), by_sub["latest_all"].to_numpy(float)
        if len(set(x)) > 2:
            def rho(indices):
                idx = indices.astype(int)
                a, b = rankdata(x[idx]), rankdata(y[idx])
                a, b = a - a.mean(), b - b.mean()
                den = np.linalg.norm(a) * np.linalg.norm(b)
                return (a @ b) / den if den else np.nan

            point, lo, hi, _ = percentile_boot(np.arange(len(x)), B, seed, stat=rho)
            yield estimate_row("census/spearman_pageviews_latest", by, "spearman", point, (lo, hi),
                           n_units=len(x), n_rows=int(records.pageviews.notna().sum()))



def reference_agreement(rows, model, *, B, seed):
    idx = ["subject", "history", "form"]
    selected = rows[rows.chosen.eq(True)][[*idx, "identity"]]
    all_forms = rows[idx].drop_duplicates().merge(selected, on=idx, how="left")
    ans = all_forms.pivot(index=idx[:2], columns="form", values="identity")
    for base in ("undated", "currently"):
        if base not in ans:
            continue
        for against in ans.columns.drop(base):
            pair = ans[[base, against]].dropna()
            matches = pair[base].eq(pair[against]).astype(float).groupby("subject").mean()
            r = bootstrap_ci(matches.to_numpy(), B=B, seed=seed)
            yield estimate_row("reference_forms/both_resolved_agreement",
                           dict(model=model, form=base, against=against), "subject_mean",
                           r["estimate"], r["ci"], n_units=r["n"], n_rows=len(pair))


def structure(rows, columns, *, B, seed):
    """Shares of the side, distances and adjacency of the holder a wrong-period answer names, per form (and pooled)
    and number of holders (and all)."""
    rows = pd.concat([rows, rows.assign(form="pooled")])
    rows = pd.concat([rows, rows.assign(holders="ALL")])
    for by, group in cells(rows, ("model", "form", "holders")):
        W = weights(group.subject, B, seed)
        for column in columns:
            values = group[column]
            levels = [(None, values.astype(float))] if set(values.dropna()) <= {True, False} else [
                (level, values.eq(level).astype(float)) for level in sorted(rows[column].dropna().unique())]
            for level, y in levels:
                cell = by if level is None else dict(by, level=level)
                yield summarize(f"structure/{column}", cell, "share", rates(y.to_numpy(), W), group)


def census(rows, strata, *, B, seed):
    """Wrong-period rate per form, overall and by stratum: sum_s(wrong_s / n_s) / sum_s(in stratum_s / n_s) over
    subjects s, resampled over subjects."""
    for by, group in cells(rows, ("model", "form")):
        n = group.groupby("subject").size()
        W = weights(np.arange(len(n)), B, seed)
        wrong = group.relation.eq("other_holder")
        for column, level, inside in [(None, None, pd.Series(True, index=group.index)),
                                      *[(c, x, group[c].eq(x)) for c in strata for x in sorted(group[c].dropna().unique())]]:
            x = inside.groupby(group.subject).sum().reindex(n.index).to_numpy() / n.to_numpy()
            y = (inside & wrong).groupby(group.subject).sum().reindex(n.index).to_numpy() / n.to_numpy()
            den = W @ x
            draws = np.divide(W @ y, den, out=np.full(len(W), np.nan), where=den > 0)
            cell = by if column is None else dict(by, stratum=column, level=level)
            yield estimate_row("census/wrong_period", cell, "subject_ratio", draws[0],
                         percentile_interval(draws[1:]), n_units=int((x > 0).sum()),
                         n_rows=int(inside.sum()), unit="subject")


def distance_bin(distance):
    return "unknown" if distance is None else str(distance) if distance <= 1 else "2-4" if distance <= 4 else ">=5"


def tenure_inputs(timeline_path):
    mentions = Counter()
    seen = set()
    tenures = defaultdict(lambda: defaultdict(set))
    if timeline_path:
        for timeline in read_jsonl(timeline_path):
            if "states" not in timeline:
                for holder in applicability(timeline):
                    tenures[timeline["history"]][holder].add(timeline["time"])
                continue
            history = "layer1:" + timeline["fact_id"]
            for state in timeline["states"]:
                for holder in state["object_qids"]:
                    tenures[history][holder].add(state["year"])
            for statement in timeline["statements"]:
                key = statement["statement_id"]
                if key not in seen:
                    seen.add(key)
                    mentions[statement["object_qid"]] += 1
    return tenures, mentions


def choice_cohort(answers, choice, tenures, model, predictors):
    if predictors is not None:
        fit = SupportFit(predictors.fit.states, tenures, predictors.fit.subject) if tenures else predictors.fit
        yield from named_value_rows(answers, fit, model, choice.forms, choice.witness_form)


def choice_inputs(answers, inputs, choice):
    """Candidate choices and the history-wide wrong-period census."""
    popularity = {r["qid"]: r for r in read_jsonl(inputs.holder_popularity)} if inputs.holder_popularity else {}
    views = {}
    if inputs.subject_views:
        rows = pd.read_csv(inputs.subject_views).dropna(subset=["median_daily_views_2022"])
        views = dict(zip(rows["subject_id"], rows["median_daily_views_2022"]))
    tenures, mentions = tenure_inputs(inputs.timelines)
    wrong, default, structures, census_rows, choices = [], [], [], [], []
    for model in sorted({m for m, _ in answers.subject}):
        pred = answers.predictors(model, far=FAR, window=W)
        choices.extend(choice_cohort(answers, choice, tenures, model, pred))
        for (m, history, form), years in answers.dated.items():
            if m != model:
                continue
            periods = answers.periods[m, history]
            undated = answers.undated.get((m, history), {})
            default_id = undated.get("identity") if not undated.get("missing") else None
            latest = max((max(v) for v in periods.values()), default=None)
            ordered = sorted(years)
            sets = {y: tuple(sorted(years[y].get("applicable") or [])) for y in ordered}
            boundaries = [y for prev, y in zip(ordered, ordered[1:]) if sets[prev] != sets[y]]
            sole = {y: s[0] for y, s in sets.items() if len(s) == 1 and not years[y].get("uncertain")}
            for year, r in years.items():
                if not completed_answer(r):
                    continue
                gold = set(sets[year])
                distance = min((min(abs(year - y), abs(year - y + 1)) for y in boundaries), default=None)
                switch = distance_bin(distance if gold else None)
                recognised, scored = answers.recognition[m, history]
                inventory = set(r.get("inventory") or [])
                unscored = len(inventory - scored)
                recognised_count = len(recognised & inventory)
                bins = ("0", "1", ">=2")
                lo, hi = bins[min(recognised_count, 2)], bins[min(recognised_count + unscored, 2)]
                census_rows.append(dict(r, switch_distance=switch, recognised=lo, recognised_scored=lo,
                                        recognised_upper=hi, recognised_scored_unscored=f"{lo}|unscored={'0' if not unscored else '>=1'}"))
                other = inventory - gold
                ids = r["identities"] or []
                if r["relation"] != "other_holder" or not ids or ids[0] not in other:
                    continue
                chosen = ids[0]
                distances = {q: abs(tenure_distance(periods[q], year)) for q in sorted(other) if periods.get(q)}
                past = [y for y in sole if y < year and sole[y] != sole.get(year)]
                future = [y for y in sole if y > year and sole[y] != sole.get(year)]
                adjacent = ({sole[max(past)]} if past else set()) | ({sole[min(future)]} if future else set())
                tenure = periods.get(chosen)
                side = ("unknown" if not tenure else "earlier" if max(tenure) < year
                        else "later" if min(tenure) > year else "mixed")
                k = len(inventory)
                holders = str(k) if k <= 3 else "4-5" if k <= 5 else "6+"
                structures.append(dict(r, side=side, wrong_distance=distance_bin(distances.get(chosen)),
                                       switch_distance=switch, holders=holders, adjacent=chosen in adjacent,
                                       default=chosen == default_id))
                label = answers.states[m, history, form, year]
                if label["cls"] != "wrong_period" or label["endorsed"] != [chosen]:
                    continue
                eligible = other - set(label["U"])
                if chosen not in eligible:
                    continue
                strengths = {}
                if pred and (history, form) in pred.fit.states:
                    for q in sorted(eligible & periods.keys()):
                        value = pred.fit.time_independent_support((history, form, q), exclude_year=year,
                                                                 window=W)
                        if value is not None:
                            strengths[q] = value
                strongest = max(strengths, key=strengths.get) if strengths else None
                nearest = min((distances[q] for q in eligible if q in distances), default=None)
                for q in sorted(eligible):
                    d = distances.get(q)
                    held = periods.get(q, ())
                    pageviews = popularity.get(q, {}).get("pageviews_monthly_mean")
                    wrong.append(dict(r, domain="real", identity=q, chosen=q == chosen,
                                      nearest=d == nearest if d is not None else None, adjacent=d == 1 if d is not None else None,
                                      strongest=q == strongest if strongest else None,
                                      default=q == default_id if default_id else None,
                                      log1p_distance=log1p(d) if d is not None else None,
                                      log1p_pageviews=log1p(pageviews) if pageviews is not None else None,
                                      statement_mentions=log1p(mentions[q]) if inputs.timelines else None,
                                      tenure_years=len(held), is_latest_holder=bool(held and max(held) == latest)))
        for (m, history), row in answers.undated.items():
            if m != model or row["missing"]:
                continue
            periods = answers.periods[m, history]
            longest = max(map(len, periods.values()), default=0)
            latest = max((max(v) for v in periods.values()), default=None)
            forms = [f for h, f in pred.fit.states if h == history] if pred else []
            for q, held in periods.items():
                alpha = [v for f in forms if (v := pred.fit.time_independent_support(
                    (history, f, q), far=pred.far)) is not None]
                recent = [v for f in forms for y in (2021, 2022, 2023, 2024)
                          for _, v in pred.lift_terms(history, f, q, y) or []]
                cand = dict(row, identity=q, chosen=q == row["identity"], is_latest_holder=max(held) == latest,
                            tenure_years=len(held), longest=len(held) == longest)
                default.append(dict(cand, domain="real", alpha=float(np.mean(alpha)) if alpha else None,
                                    ts_recent=float(np.mean(recent)) if recent else None,
                                    alpha_missing=not alpha, ts_missing=not recent))
                ids = row["identities"] or []
                default.append(dict(cand, domain="p_census", chosen=bool(ids and ids[0] == q),
                                    pageviews=views.get(row["subject"]), unlinked=row.get("category") == "unresolved_identity"
                                    and row.get("tier") != "ambiguous" and (not ids or ids[0] not in periods)))
    return {name: pd.DataFrame(records) for name, records in
            zip(("wrong", "default", "structure", "census", "choices"),
                (wrong, default, structures, census_rows, choices))}


@analyse
def analyse(cfg, result):
    a, out = cfg.study, result.out
    paths = a.inputs
    raw = {}
    if not any(paths[key] for key in ("wrong", "default", "structure", "census", "choices")):
        inputs = AnswerInputs(paths.answers, paths.answer_scores, outcomes=paths.outcomes, undated=paths.undated)
        if a.choice_only:
            model = cfg.model.name
            pred = inputs.predictors(model, far=FAR, window=W)
            raw["choices"] = pd.DataFrame(choice_cohort(inputs, a.choice, tenure_inputs(paths.timelines)[0], model, pred))
        else:
            raw = choice_inputs(inputs, paths, a.choice)
    selected = read(paths.choices) if paths.choices else raw.get("choices")
    if selected is not None and not selected.empty:
        columns = [k for k in (*table.ROWS, *CHOICE_SUMMARY) if k in selected]
        table.write(out / "choice_rows.jsonl", selected[columns].astype(object).where(selected[columns].notna(), None)
                    .to_dict("records"), "rows", CHOICE_SUMMARY)
        result.add(selected, config(a.choice.estimands), run=run_info(cfg))
    for key, fn in (("structure", structure), ("census", census)):
        data = read(paths[key]) if paths[key] else raw.get(key)
        if data is not None and not data.empty:
            result.rows.extend(fn(data, **a[key]))
    for kind in ("wrong", "default"):
        path = paths[kind]
        data = read(path) if path else raw.get(kind)
        if data is None or data.empty:
            continue
        columns = {c: CHOICE[c] for c in CHOICE if c in data}
        if path:
            table.write(out / f"{kind}_rows.jsonl", read_jsonl(Path(path)), "rows", columns)
        else:
            records = data.astype(object).where(data.notna(), None)[[c for c in table.ROWS if c in data] + list(columns)]
            table.write(out / f"{kind}_rows.jsonl", records.to_dict("records"), "rows", columns)
        for field in CHOICE:
            if field not in data:
                data[field] = None
        reference = data[data.domain.eq("reference_forms")]
        for by, rows in cells(reference, ("model",)):
            result.rows.extend(reference_agreement(rows, by["model"], B=a.census_B, seed=a.census_seed))
        data = data[~data.domain.eq("reference_forms")]
        for by, rows in cells(data, ("model", "form", "domain")):
            if by["domain"] == "p_census":
                result.rows.extend(census_preference(rows, by, B=a.census_B, seed=a.census_seed))
                continue
            rows = rows.copy()
            if kind == "default":
                rows["tenure_years"] = np.log(rows.tenure_years.astype(float))
            specs = a.models[kind]
            args = dict(B=a.fit_B, seed=a.seeds[kind])
            for name, options in specs.items():
                selected = rows
                if options.get("common"):
                    common = rows.groupby("unit")[list(options.common)].transform("count")
                    size = rows.groupby("unit").unit.transform("size")
                    selected = rows[common.eq(size, axis=0).all(axis=1)]
                fields = list(options.fields)
                if kind == "default" and "alpha_missing" in fields:
                    selected = selected[selected.groupby("unit").alpha.transform("count") >= 2]
                    avg = selected.groupby("unit").alpha.transform("mean")
                    selected = selected.assign(alpha=(selected.alpha.astype(float) - avg).fillna(0),
                                               ts_recent=selected.ts_recent.fillna(0))
                got = conditional(selected, fields, **args, ridge=a.ridge[kind],
                                  standardized=kind == "default", cross_validate=kind == "default")
                for term, statistic, values, samples in got:
                    result.rows.append(summarize(f"{kind}/{name}/{term}", by, statistic, values, samples))
            for name, statistic, values, samples in describe(rows, a.descriptive[kind], **args):
                result.rows.append(summarize(f"{kind}/{name}", by, statistic, values, samples))
            if kind == "wrong":
                for stratum, selected in rows.groupby("stratum"):
                    for name, statistic, values, samples in describe(selected, a.descriptive[kind], **args):
                        result.rows.append(summarize(f"{kind}/{name}", dict(by, stratum=stratum), statistic, values, samples))


STAGES = {"analyse": analyse}
