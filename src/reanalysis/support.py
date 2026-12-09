"""One holder-by-state support panel and declared analyses of its columns."""
import re
import unicodedata
from collections import defaultdict
from itertools import combinations
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd

from src.reanalysis.value_support import StatePredictors, SupportFit, nearest_tenure_margin, scored_holders
from src.core import table
from src.data.history import history_support
from src.reanalysis.answer_inputs import answer_class, answer_score_bank, resolved_answers
from src.reanalysis.models import binary_cv, binary_cv_scores, interval, random_intercept, subject_mean
from src.reanalysis.tables import analyse, cells, config, read
from src.core.known import applicability
from src.core.stats import estimate_row
from src.core.stats import percentile_boot, rank_correlation, where

OUTSIDE_RELATIONS = {"unsupported_name", "other_subject", "other_relation", "other_layer1"}
HOLDER_COLUMNS = dict(eligible=bool, uncertain=bool, named=bool, correct=bool, wrong_period=bool,
                      known=bool, primary_singleton=bool, distance=int, tenure=int, score=float, strength=float,
                      kernel=float, lift=float,
                      lift_split=float, baseline_split=float)
STATE_COLUMNS = dict(wrong_period=bool, correct=bool, outside=bool, known=bool, same_form_known=bool,
                     answered_known=bool, gold_lift=float,
                     far_margin=float, near_lift_other=float, near_lift_gold=float, near_lift_delta=float,
                     near_distance=int, asked_gap=float, boundary=float, ts=float, gap=float,
                     actual=float, strength=float, kernel=float, additive=float, strength_removed=float,
                     answered_strength_gap=float, baseline_gap=float, nearest=float, strongest=float, near1=float,
                     undated_margin=float, adjusted_undated_margin=float, home_far_gap=float, name_prior_gap=float,
                     competition_sharp=float, competition_equal=float, competition_lift=float,
                     competition_sharp_lift=float, raw_hit=float, strength_removed_hit=float, kernel_hit=float,
                     other_form_gold_lift=float, other_form_answered_lift=float, other_form_gap=float)


def boundary_pairs(panel, years, periods, *, window):
    """Support swing between two adjacent holders measured away from the boundary trial."""
    order = [q for _, q in sorted((min(v), q) for q, v in periods.items() if v)]
    for left, right in zip(order, order[1:]):
        deep = [[(y, sc[right] - sc[left]) for y, sc in panel.S.items()
                 if left in sc and right in sc and y in periods[q] and abs(panel.dist[other][y]) >= 2]
                for q, other in ((left, right), (right, left))]
        for t, st in years.items():
            if st["G"] == [left]:
                other = right
            elif st["G"] == [right]:
                other = left
            else:
                continue
            if st["cls"] not in ("correct", "wrong_period") or abs(panel.dist[other][t]) != 1:
                continue
            sides = [[m for y, m in part if abs(y - t) > window] for part in deep]
            if all(sides):
                error = st["cls"] == "wrong_period" and other in st["endorsed"]
                a, b = map(np.mean, sides)
                yield t, dict(sharpness=float(b - a), offset=float((a + b) / 2 * (1 if other == right else -1)),
                              wrong_period=error, correct=not error)


def build_panel(rows, scores, *, far, window, timelines=None, witness_form=None, swaps=None, tier="primary",
                bystanders="all", strength_far=None):
    """Return the holder panel and the one-row-per-state contrasts derived from it."""
    if rows.row.duplicated().any():
        raise ValueError("support rows need unique row ids in their accompanying scores table")
    by_row = answer_score_bank(rows, scores)
    timeline = defaultdict(lambda: defaultdict(set))
    if timelines is not None:
        for row in timelines.to_dict("records"):
            if "states" in row:
                history = history_support(row)
                for year in history.years:
                    for holder in history.applicability(year, tier)["applicable_ids"]:
                        timeline[history.history_id][holder].add(year)
            else:
                for holder in applicability(row, tier):
                    timeline[row["history"]][holder].add(row["time"])
    for _, group in cells(rows, ("model",)):
        periods, states, subject = defaultdict(lambda: defaultdict(set)), defaultdict(dict), {}
        source_rows, undated_scores = {}, {}
        for r in group.to_dict("records"):
            h, y, f, labels = r["history"], r["time"], r["form"], r["labels"] or {}
            if r["role"] != "native" or r.get("state_kind", "annual") != "annual":
                continue
            if f == "undated":
                if not r["missing"] and r["row"] in by_row:
                    undated_scores[h] = by_row[r["row"]]
                continue
            if y is None or pd.isna(y):
                continue
            y = int(y)
            G = applicability(r, tier)
            U = r.get("primary_uncertain") if tier == "primary" else None
            if U is None:
                U = labels.get("uncertain", r.get("uncertain") or [])
            for holder in G:
                periods[h][holder].add(y)
            if r["row"] not in by_row:
                continue
            if y in states[h, f]:
                raise ValueError(f"duplicate support state: {h}, {f}, {y}")
            subject[h] = r["subject"]
            cls = answer_class(r, tier)
            endorsed = r.get("endorsed") if tier == "primary" else None
            states[h, f][y] = dict(scores=by_row[r["row"]], G=G, U=U, cls=cls,
                                   endorsed=(r["identities"] or []) if endorsed is None else endorsed,
                                   hd=r.get("handover_distance"))
            source_rows[h, f, y] = r
        if not states:
            continue
        fit = SupportFit(states, timeline or periods, subject)
        periods = fit.valid
        predictors = StatePredictors(fit, far=far, window=window, bystanders=bystanders)
        forms_by_history, correct_holders = defaultdict(list), {}
        for (history, form), years in states.items():
            forms_by_history[history].append(form)
            correct_holders[history, form] = {st["G"][0] for st in years.values()
                                              if st["cls"] == "correct" and len(st["G"]) == 1}
        answered, pending = set(), []
        for (h, f), years in states.items():
            panel = predictors.panels[h, f]
            swapped = {y: {q: v for q, v in sc.items() if q in panel.dist and v is not None}
                       for y in years if (sc := (swaps or {}).get((group.model.iloc[0], h, f, y, "mismatch")))}
            home_matched = {y: panel.S[y] for y in swapped}
            undated_home, undated_swap = [(swaps or {}).get((group.model.iloc[0], h, "undated", None, arm), {})
                                          for arm in ("native", "mismatch")]
            prior_adjusted = {q: v - undated_swap[q] for q, v in undated_home.items()
                              if v is not None and undated_swap.get(q) is not None}
            fold = fit.fold_of[subject[h]]
            for y, pair in boundary_pairs(panel, years, periods[h], window=window):
                yield "boundary_pair", dict(subject=subject[h], model=source_rows[h, f, y]["model"],
                                            form=f, arm="native", history=h, time=y, **pair)
            witnesses = correct_holders[h, f]
            reference_witnesses = correct_holders.get((h, witness_form or f), set())
            for y, state in years.items():
                row = {k: (int(v) if table.ROWS[k] is int else v) for k, v in source_rows[h, f, y].items()
                       if k in table.ROWS and k != "row" and v is not None and not (isinstance(v, float) and np.isnan(v))}
                cands = scored_holders(state, periods.get(h, {}))
                g = state["G"][0] if len(state["G"]) == 1 else None
                named = state["endorsed"]
                core = dict(wrong_period=state["cls"] == "wrong_period", correct=state["cls"] == "correct")
                alpha, kernel, lifts = {}, {}, {}
                for q in cands:
                    alpha[q] = fit.time_independent_support((h, f, q), exclude_year=y, window=window,
                                                            far=far if strength_far is None else strength_far)
                    kernel[q] = fit.kernel_at(h, q, y, fold)
                    terms = predictors.lift_terms(h, f, q, y)
                    lifts[q] = float(np.mean([v for _, v in terms])) if terms else None
                    yield "holder", dict(row, **core, identity=q, eligible=q in state["G"], uncertain=q in state["U"],
                                         named=q in named, known=q in witnesses, primary_singleton=g is not None,
                                         distance=int(panel.dist[q][y]),
                                         tenure=len(periods[h][q]), score=float(state["scores"][q]),
                                         strength=alpha[q], kernel=float(kernel[q]), lift=lifts[q])
                if g not in cands or len(cands) < 2:
                    continue
                others = [q for q in cands if q != g]
                st = dict(row, **core, known=g in reference_witnesses, same_form_known=g in witnesses, gold_lift=lifts[g],
                          outside=state["cls"] in OUTSIDE_RELATIONS)
                if core["correct"] or core["wrong_period"]:
                    raw = state["scores"]
                    distance = predictors.boundary_distance(h, state, y, others)
                    near = nearest_tenure_margin(panel, g, y)
                    st.update(boundary=distance, ts=predictors.time_specific(h, f, g, y),
                              gap=predictors.gap(h, f, g, y, cands),
                              actual=float(raw[g] - max(raw[q] for q in others)),
                              far_margin=None if near is None else near.far,
                              near_lift_other=None if near is None else float(near.lift_w),
                              near_lift_gold=None if near is None else float(near.lift_g),
                              near_lift_delta=None if near is None else float(near.lift_g - near.lift_w),
                              near_distance=None if near is None else abs(panel.dist[near.w][y]))
                    complete = [q for q in others if alpha[q] is not None]
                    chosen = named[0] if len(named) == 1 else None
                    first = named[0] if named else None
                    if alpha[g] is not None and complete and core["correct"] and f == witness_form and first == g:
                        answered.add((h, g))
                    if alpha[g] is not None and complete:
                        strongest = max(alpha[q] for q in complete)
                        lifted = max(raw[g], alpha[g] + fit.kernel[fit.bin_index(0)])
                        st.update(competition_sharp=float(raw[g] > strongest), competition_lift=float(
                                  lifted > max(raw[q] for q in complete)), competition_sharp_lift=float(lifted > strongest))
                        for k, v in (("strength", alpha), ("kernel", kernel),
                                     ("additive", {q: alpha[q] + kernel[q] for q in [g, *complete]}),
                                     ("strength_removed", {q: raw[q] - alpha[q] for q in [g, *complete]})):
                            st[k] = float(v[g] - max(v[q] for q in complete))
                        st.update(raw_hit=float(raw[g] > max(raw[q] for q in complete)),
                                  competition_equal=float(st["strength_removed"] > 0),
                                  strength_removed_hit=float(st["strength_removed"] > 0), kernel_hit=float(st["kernel"] > 0))
                    # The undated and paired-score analyses require two out-of-tenure observations.
                    def has_reference(q):
                        return alpha[q] is not None or fit.time_independent_support((h, f, q), y, window, far=1) is not None

                    on_roster = has_reference(g) and any(has_reference(q) for q in others)
                    if on_roster:
                        matched = [q for q in others if undated_home.get(q) is not None]
                        if matched and g in prior_adjusted and all(q in prior_adjusted for q in matched):
                            st["adjusted_undated_margin"] = float(
                                prior_adjusted[g] - max(prior_adjusted[q] for q in matched))
                        if h in undated_scores and g in undated_scores[h]:
                            u_rivals = [undated_scores[h][q] for q in others if q in undated_scores[h]]
                            if u_rivals:
                                st["undated_margin"] = float(undated_scores[h][g] - max(u_rivals))
                    else:
                        st.update(far_margin=None, near_lift_other=None, near_lift_gold=None, near_lift_delta=None,
                              near_distance=None)
                    if core["wrong_period"] and first in others and panel.dist[first][y] != 0 and complete \
                            and alpha[g] is not None:
                        nearest = max(complete, key=lambda q: (kernel[q], -abs(panel.dist[q][y])))
                        st.update(nearest=float(first == nearest), near1=float(abs(panel.dist[first][y]) == 1),
                                  strongest=float(first == max(complete, key=alpha.__getitem__)))
                    if core["wrong_period"] and chosen in others:
                        if on_roster:
                            st["asked_gap"] = float(raw[chosen] - raw[g])
                            far_rows = [v for v in swapped if abs(y - v) > window
                                        and all(abs(panel.dist[q][v]) >= far and q in swapped[v] and q in panel.S[v]
                                                for q in (g, chosen))]
                            if far_rows:
                                for field, scores_by_year in (("home_far_gap", panel.S), ("name_prior_gap", swapped)):
                                    st[field] = float(np.mean([scores_by_year[v][chosen] - scores_by_year[v][g]
                                                               for v in far_rows]))
                            bg, bw = panel.lift(g, y, pair=(g, chosen)), panel.lift(chosen, y, pair=(g, chosen))
                            if bg is not None and bw is not None:
                                st["baseline_gap"] = float((panel.S[y][g] - panel.S[y][chosen]) - (bg - bw))
                        if panel.dist[chosen][y] != 0 and chosen in complete and alpha[g] is not None:
                            st["answered_strength_gap"] = float(alpha[g] - alpha[chosen])
                if core["wrong_period"] and len(named) == 1 and named[0] != g:
                    w = named[0]
                    for other_form in (of for of in forms_by_history[h] if of != f):
                        other = states[h, other_form].get(y)
                        if not other or not all(other["scores"].get(q) is not None for q in (g, w)):
                            continue
                        alternate = [fit.time_independent_support((h, other_form, q), exclude_year=y, window=window, far=far) for q in (g, w)]
                        if None in alternate:
                            continue
                        yield "other_form", dict(st, source_form=other_form,
                                                 other_form_gold_lift=other["scores"][g] - alternate[0],
                                                 other_form_answered_lift=other["scores"][w] - alternate[1],
                                                 other_form_gap=alternate[0] - alternate[1])
                pending.append((g, st))
            for q in panel.dist:
                own = [y for y, r in years.items() if r["G"] == [q] and r["cls"] in ("correct", "wrong_period")]
                r = source_rows[h, f, own[0]] if own else None
                if r is None:
                    continue
                holder = dict(study="support", model=r["model"], form=f, subject=subject[h], history=h, unit=f"{h}:{q}",
                              arm="native", role="native", identity=q, known=q in witnesses, tenure=len(periods[h][q]))
                paired_lifts = [(a, b) for y in own if y in swapped
                                if (a := panel.lift(q, y, score_at=home_matched)) is not None
                                and (b := panel.lift(q, y, score_at=swapped)) is not None]
                if paired_lifts:
                    a, b = np.mean(paired_lifts, axis=0)
                    yield "mismatch_lift", dict(holder, home=float(a), mismatch=float(b))
                refs = sorted(y for y, sc in panel.S.items() if q in sc and abs(panel.dist[q][y]) >= far)
                if len(refs) < 4:
                    continue
                ref = {y: panel.S[y] for y in refs[::2]}
                lift = [v for y in own if (v := panel.lift(q, y, score_ref=ref)) is not None]
                base = [v for y in refs[1::2] if (v := panel.relative_level(q, y, panel.S[y])) is not None]
                name = [v for y in refs[1::2] if y in swapped
                        and (v := panel.relative_level(q, y, swapped[y])) is not None]
                if lift and base:
                    yield "baseline", dict(holder, lift_split=float(np.mean(lift)), baseline_split=float(np.mean(base)),
                                           name_prior=float(np.mean(name)) if name else None)
        for g, st in pending:
            yield "state", dict(st, answered_known=(st["history"], g) in answered)


def baseline_estimates(rows, *, B, seed):
    for by, data in cells(rows):
        for known, cohort in data.groupby("known", sort=False):
            for field in ("lift_split", "baseline_split", "name_prior"):
                values = cohort.groupby("subject")[field].mean().dropna().astype(float).to_dict()
                if not values:
                    continue
                yield subject_mean(f"lift_and_baseline/{field}", dict(by, known=bool(known)), values,
                                   n_rows=len(cohort), B=B, seed=seed)
        for name, predictor in (("within_history", "lift_split"), ("baseline_vs_tenure", "tenure")):
            per = defaultdict(list)
            for _, group in data.groupby("history"):
                a, b = group[predictor].astype(float), group.baseline_split.astype(float)
                if len(group) >= 4 and min(a.nunique(), b.nunique()) > 1:
                    per[group.subject.iloc[0]].append(rank_correlation(a, b))
            yield subject_mean(f"lift_and_baseline/{name}", by, {k: np.mean(v) for k, v in per.items()},
                               n_rows=sum(map(len, per.values())), B=B, seed=seed, statistic="spearman")


def pooled(rows):
    panel = pd.concat([rows, rows.assign(form="pooled")], ignore_index=True)
    return panel.assign(unit=panel.index.astype(str))


def lift_frames(holders, *, max_distance, witness_form):
    single = holders.primary_singleton.eq(True)
    tuned = holders[single & (holders.distance.ne(0) | holders.eligible.eq(True)) &
                    holders.distance.abs().le(max_distance)].dropna(subset=["lift"])
    tuned = pooled(tuned.assign(distance=tuned.distance.abs()))
    tuned["elicited"] = tuned.known.where(tuned.form.eq(witness_form))
    own_all = holders[single & holders.eligible.eq(True) & (holders.correct.eq(True) | holders.wrong_period.eq(True))]
    keys = ["model", "form", "subject", "history", "identity"]
    own = own_all.groupby(keys, as_index=False).agg(lift=("lift", "mean"), elicited=("correct", "any"))
    return tuned, own.assign(unit=own.index.astype(str), arm="native")


def outside_frames(rows, *, tier, denominator):
    eligible = rows.role.eq("native") & rows.time.notna()
    if denominator == "observed":
        eligible &= rows.missing.isna()
    clean = rows[eligible].copy()
    clean["outcome"] = [answer_class(r, tier) if pd.isna(r["missing"]) else None for r in clean.to_dict("records")]
    values, units = [], []
    clean["norm_text"] = clean.text.map(lambda s: re.sub(r"[^a-z0-9 ]", "", unicodedata.normalize(
        "NFKD", str(s or "").lower()).encode("ascii", "ignore").decode()).strip())
    for by, group in cells(clean):
        if denominator != "observed":
            by["denominator"] = denominator
        for _, hist in group.groupby("history", sort=False):
            subject = hist.subject.iloc[0]
            ys = {int(r["time"]): r for r in hist.to_dict("records")}
            n = len(ys)
            n_correct = sum(r["outcome"] == "correct" for r in ys.values())
            app = {y: applicability(r, tier) for y, r in ys.items()}
            known = {app[y][0] for y, r in ys.items() if r["outcome"] == "correct" and len(app[y]) == 1}
            outs = [y for y, r in ys.items() if r["outcome"] in OUTSIDE_RELATIONS]

            def add(name, value, unit):
                values.append(dict(by, subject=subject, unit=unit, arm=name, value=float(value)))

            if n >= 10:
                share = n_correct / n
                b = "zero" if n_correct == 0 else "0-.3" if share < .3 else ".3-.7" if share < .7 else ">=.7"
                add(f"outside_rate/{b}", len(outs) / n, hist.history.iloc[0])
                units.append(dict(estimand="outside_history/accuracy_scatter", by=by, unit=str(hist.history.iloc[0]),
                                  subject=subject, n_rows=n, correct_rate=share, outside_rate=len(outs) / n))
            for y in outs if denominator == "observed" else ():
                if len(app[y]) != 1:
                    continue
                unit = ys[y]["unit"]
                add("valid_answered_elsewhere", app[y][0] in known, unit)
                add("outside_from_no_correct_history", n_correct == 0, unit)
                nb = ys.get(y + 1)
                r = ys[y]
                if nb and nb["outcome"] in OUTSIDE_RELATIONS:
                    add("same_text_next_year", nb["norm_text"] == r["norm_text"], unit)
    return pd.DataFrame(values), units


@where
def support_scored_answer(rows):
    return rows.correct.eq(True) | rows.wrong_period.eq(True)


@where
def support_far_and_lift(rows):
    return rows["far_margin"].notna() & rows["gold_lift"].notna()


@where
def support_name_pair(rows):
    return rows["home_far_gap"].notna() & rows["name_prior_gap"].notna()


def joint(rows, models, *, B, seed, repeats, folds, strata, extra_models):
    data = rows[rows.correct.eq(True) | rows.wrong_period.eq(True)].dropna(subset=["ts", "gap", "boundary"])
    data = pooled(data)
    results = []
    for by, group in cells(data):
        group = group.assign(boundary=np.log(group.boundary.astype(float).clip(lower=.5)))
        y = group.wrong_period.to_numpy(int)
        if np.unique(y).size < 2:
            continue
        if group.subject.nunique() < 2:
            continue
        draws, oof = {}, {}
        subjects = group.subject.to_numpy()
        for name, fields in models.items():
            if name == "ts+gap+bd":
                draws[name], oof[name] = binary_cv_scores(group[list(fields)].to_numpy(float), y, subjects,
                                                          B=B, seed=seed, repeats=repeats, folds=folds)
            else:
                draws[name] = binary_cv(group[list(fields)].to_numpy(float), y, subjects,
                                        B=B, seed=seed, repeats=repeats, folds=folds)
            point, lo, hi = interval(draws[name])
            results.append(estimate_row(f"joint_support_model/{name}", by, "auroc_cv", point, (lo, hi),
                                    n_units=group.subject.nunique(), n_rows=len(group), B=B, seed=seed))
        if oof.get("ts+gap+bd"):
            scores = np.asarray(oof["ts+gap+bd"])
            _, cluster = np.unique(subjects, return_inverse=True)
            by_sub = [np.flatnonzero(cluster == i) for i in np.unique(cluster)]

            def recall(draw):
                ix = np.concatenate([by_sub[i] for i in draw.astype(int)])
                yy = y[ix]
                if yy.min() == yy.max():
                    return np.nan
                return np.mean(scores[:, ix[yy == 1]] > np.median(scores[:, ix[yy == 0]], axis=1, keepdims=True))

            p_rec, lo, hi, _ = percentile_boot(np.arange(len(by_sub)), B, seed, stat=recall)
            results.append(estimate_row("joint_support_model/recall_above_median_correct", by, "share", p_rec, (lo, hi),
                                    n_units=len(by_sub), n_rows=len(group), B=B, seed=seed))
        known_field = group.same_form_known if group["same_form_known"].notna().any() else group.known
        for label, known in strata.items():
            subset = group[group.correct.eq(True) | (group.wrong_period.eq(True) & known_field.eq(known))]
            yy = subset.wrong_period.to_numpy(int)
            if yy.sum() >= 5 and (yy == 0).sum() >= 5 and subset.subject.nunique() >= 2:
                for name in ("bd", "ts+gap+bd"):
                    if name in models:
                        point, lo, hi = interval(binary_cv(subset[list(models[name])].to_numpy(float), yy,
                                                           subset.subject.to_numpy(), B=B, seed=seed,
                                                           repeats=repeats, folds=folds))
                        results.append(estimate_row(f"joint_support_model/{label}/{name}", by, "auroc_cv", point, (lo, hi),
                                                n_units=subset.subject.nunique(), n_rows=len(subset), B=B, seed=seed))
        for name, fields in extra_models.items():
            subset = group.dropna(subset=list(fields))
            yy = subset.wrong_period.to_numpy(int)
            if np.unique(yy).size == 2 and subset.subject.nunique() >= 2:
                point, lo, hi = interval(binary_cv(subset[list(fields)].to_numpy(float), yy, subset.subject.to_numpy(),
                                                   B=B, seed=seed, repeats=repeats, folds=folds))
                results.append(estimate_row(f"joint_support_model/{name}", by, "auroc_cv", point, (lo, hi),
                                        n_units=subset.subject.nunique(), n_rows=len(subset), B=B, seed=seed))
        players = ("ts", "gap", "bd")

        def value(keys):
            name = "+".join(p for p in players if p in keys)
            return draws[name] - .5 if name else np.zeros(B + 1)

        total = value(players)
        for p in players:
            others = [o for o in players if o != p]
            shapley = sum(factorial(k) * factorial(2 - k) / 6 * (value((*s, p)) - value(s))
                          for k in range(3) for s in combinations(others, k))
            shares = np.divide(shapley, total, out=np.full(B + 1, np.nan), where=total != 0)
            point, lo, hi = interval(shares)
            results.append(estimate_row(f"joint_support_model/shapley_{p}", by, "share", point, (lo, hi),
                                    n_units=group.subject.nunique(), n_rows=len(group), B=B, seed=seed))
        if group.subject.nunique() >= folds and len(group) >= 50:
            fields = ["ts", "gap", "boundary"]
            original = group[fields].astype(float)
            mean = original.groupby(group.subject).transform("mean")
            design = pd.concat([(original - mean).add_suffix("_within"), mean.add_suffix("_between")], axis=1)
            design = design.reindex(columns=[f"{field}_{part}" for field in fields for part in ("within", "between")])
            X = ((design - design.mean()) / design.std(ddof=0).replace(0, 1)).to_numpy(float)
            coefficients, errors = random_intercept(X, y, group.subject.to_numpy())
            results.extend(estimate_row(f"joint_support_model/{term}/se", by, "standard_error", se,
                                    n_units=group.subject.nunique(), n_rows=len(group))
                           for term, se in zip(design.columns, errors))
            results.extend(estimate_row(f"joint_support_model/{term}", by, "logit_coefficient", coeff,
                                    n_units=group.subject.nunique(), n_rows=len(group))
                           for term, coeff in zip(design.columns, coefficients))
    return results


def swap_scores(rows, scores):
    """Match the two prompt subjects' banks by home history, wording, and dated or undated query."""
    bank = table.score_bank(scores) | table.score_bank(scores, "holder")
    return {(r.model, r.history, r.form, int(r.time) if not pd.isna(r.time) else None, r.arm): bank[r.row]
            for r in rows.itertuples() if not r.missing and r.row in bank}


@analyse
def analyse(cfg, result):
    a, out = cfg.study, result.out
    def emit(rows, spec):
        if not rows.empty:
            result.add(rows, config(spec))

    if a.inputs.features:
        if a.bystanders != "all":
            raise ValueError("bystander selection requires source rows and scores; unset study.inputs.features")
        rows = read(a.inputs.features)
    else:
        built = defaultdict(list)
        timelines = read(a.inputs.timelines) if a.inputs.timelines else None
        raw_rows = read(a.inputs.rows)
        if a.inputs.get("outcomes"):
            raw_rows = resolved_answers(raw_rows, read(a.inputs.outcomes))
        swaps = None
        if a.inputs.swap_rows:
            p = Path(a.inputs.swap_rows)
            swaps = swap_scores(read(p), read(p.with_name("scores.jsonl"), "scores"))
        for kind, record in build_panel(raw_rows, read(a.inputs.scores, "scores"), swaps=swaps,
                                        far=a.far, window=a.window, timelines=timelines, witness_form=a.witness_form,
                                        tier=a.applicability, bystanders=a.bystanders, strength_far=a.get("strength_far")):
            built[kind].append(record)
        table.write(out / "rows.jsonl", built["holder"], "rows", HOLDER_COLUMNS)
        rows = pd.DataFrame(built["state"]) if built["state"] else raw_rows.iloc[:0].copy()
        for denominator in a.outside_denominators:
            panel, units = outside_frames(raw_rows, tier=a.applicability, denominator=denominator)
            result.units.extend(units)
            spec = config(a.outside_estimand)
            if denominator != "observed":
                spec["by"].append("denominator")
            if not panel.empty:
                start = len(result.rows)
                units = result.add(panel, [spec])
                for row in result.rows[start:] + units:
                    row["by"] = dict(row["by"])
                    row["estimand"] = f'outside_history/{row["by"].pop("arm")}'
        if built["baseline"]:
            baseline = pd.DataFrame(built["baseline"])
            result.rows.extend(baseline_estimates(baseline, B=a.B, seed=a.seed))
            emit(baseline, a.baseline_estimands)
        if built["holder"]:
            tuning, own = lift_frames(pd.DataFrame(built["holder"]), max_distance=a.max_distance,
                                      witness_form=a.witness_form)
            emit(tuning, a.holder_estimands)
            emit(own, a.in_tenure_estimands)
        if built["mismatch_lift"]:
            frame = pd.DataFrame(built["mismatch_lift"]).drop(columns="arm")
            emit(frame.melt(id_vars=["model", "form", "subject", "unit", "known"], value_vars=["home", "mismatch"],
                            var_name="arm", value_name="lift"), a.mismatch_estimands)
        for kind, spec in (("boundary_pair", a.pair_estimands), ("other_form", a.cross_form_estimands)):
            if built[kind]:
                frame = pd.DataFrame(built[kind])
                emit(pooled(frame), spec)
        pd.DataFrame(built["boundary_pair"]).to_json(out / "boundary_pairs.jsonl", orient="records", lines=True,
                                                     double_precision=15)
    for key in STATE_COLUMNS:
        if key not in rows:
            rows[key] = None
    if rows.empty:
        return
    emit(pooled(rows), a.state_estimands)
    rows.to_json(out / "state_rows.jsonl", orient="records", lines=True, double_precision=15)
    result.rows[:0] = joint(rows, a.models, B=a.B, seed=a.joint_seed, repeats=a.repeats, folds=a.folds,
                    strata=a.joint_strata, extra_models=a.joint_extra_models)


STAGES = {"analyse": analyse}
