"""One holder-by-state support panel and declared analyses of its columns."""
import re
import unicodedata
from collections import defaultdict
from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd

from src.reanalysis.value_support import StatePredictors, SupportFit, nearest_tenure_margin, scored_holders
from src.core import table
from src.core.known import LEGACY_CATEGORIES
from src.reanalysis.answer_inputs import labeled_applicable
from src.reanalysis.models import binary_cv, binary_cv_scores, interval, random_intercept, subject_mean
from src.reanalysis.tables import cells, estimate, read, write
from src.core.stats import cluster_auroc, percentile_boot, rank_correlation, unit_bootstrap
from src.utils.hashing import seeded_int

OUTSIDE_RELATIONS = {"unsupported_name", "other_subject", "other_relation", "other_layer1"}
HOLDER_COLUMNS = dict(eligible=bool, uncertain=bool, named=bool, correct=bool, wrong_period=bool,
                      known=bool, distance=int, tenure=int, score=float, strength=float, kernel=float, lift=float,
                      lift_split=float, baseline_split=float)
STATE_COLUMNS = dict(wrong_period=bool, correct=bool, outside=bool, known=bool, answered_known=bool, gold_lift=float,
                     away_lift=float, far_margin=float, near_lift_other=float, boundary=float, ts=float, gap=float,
                     actual=float, strength=float, kernel=float, additive=float, strength_removed=float,
                     answered_strength_gap=float, baseline_gap=float, nearest=float, strongest=float, near1=float,
                     undated_margin=float, competition_sharp=float, competition_equal=float, competition_lift=float,
                     competition_sharp_lift=float, raw_hit=float, strength_removed_hit=float, kernel_hit=float,
                     other_form_gold_lift=float, other_form_answered_lift=float, other_form_gap=float)


def build_panel(rows, scores, *, far, window, timelines=None, witness_form=None):
    """Return the holder panel and the one-row-per-state contrasts derived from it."""
    if rows.row.duplicated().any():
        raise ValueError("support rows need unique row ids in their accompanying scores table")
    by_row = table.score_bank(scores) | table.score_bank(scores, "holder")
    timeline = defaultdict(lambda: defaultdict(set))
    if timelines is not None:
        for row in timelines.to_dict("records"):
            for holder in row["labels"]["applicable"]:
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
            G = r.get("primary_applicable")
            if G is None:
                G = labeled_applicable(r)
            U = labels.get("uncertain", r.get("uncertain") or [])
            for holder in G:
                periods[h][holder].add(y)
            if r["missing"] or r["row"] not in by_row:
                continue
            if y in states[h, f]:
                raise ValueError(f"duplicate support state: {h}, {f}, {y}")
            subject[h] = r["subject"]
            cls = LEGACY_CATEGORIES.get(r["relation"], r["relation"])
            states[h, f][y] = dict(scores=by_row[r["row"]], G=G, U=U, cls=cls,
                                   endorsed=r["identities"] or [], hd=r.get("handover_distance"))
            source_rows[h, f, y] = r
        if not states:
            continue
        fit = SupportFit(states, timeline or periods, subject)
        periods = fit.valid
        predictors = StatePredictors(fit, far=far, window=window)
        forms_by_history, correct_holders = defaultdict(list), {}
        for (history, form), years in states.items():
            forms_by_history[history].append(form)
            correct_holders[history, form] = {st["G"][0] for st in years.values()
                                              if st["cls"] == "correct" and len(st["G"]) == 1}
        answered, pending = set(), []
        for (h, f), years in states.items():
            panel = predictors.panels[h, f]
            fold = fit.fold_of[subject[h]]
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
                    alpha[q] = fit.time_independent_support((h, f, q), exclude_year=y, window=window)
                    kernel[q] = fit.kernel_at(h, q, y, fold)
                    terms = predictors.lift_terms(h, f, q, y)
                    lifts[q] = float(np.mean([v for _, v in terms])) if terms else None
                    yield "holder", dict(row, **core, identity=q, eligible=q in state["G"], uncertain=q in state["U"],
                                         named=q in named, known=q in witnesses, distance=int(panel.dist[q][y]),
                                         tenure=len(periods[h][q]), score=float(state["scores"][q]),
                                         strength=alpha[q], kernel=float(kernel[q]), lift=lifts[q])
                if g not in cands or len(cands) < 2:
                    continue
                others = [q for q in cands if q != g]
                st = dict(row, **core, known=g in reference_witnesses, gold_lift=lifts[g],
                          outside=state["cls"] in OUTSIDE_RELATIONS)
                if core["correct"] or core["wrong_period"]:
                    raw = state["scores"]
                    distance = predictors.boundary_distance(h, state, y, others)
                    ts, away, _ = predictors.time_specific(h, f, g, y)
                    near = nearest_tenure_margin(panel, g, y)
                    st.update(boundary=distance, ts=ts, away_lift=away, gap=predictors.gap(h, f, g, y, cands),
                              actual=float(raw[g] - max(raw[q] for q in others)),
                              far_margin=None if near is None else near.far,
                              near_lift_other=None if near is None else float(near.lift_w))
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
                        if h in undated_scores and g in undated_scores[h]:
                            u_rivals = [undated_scores[h][q] for q in others if q in undated_scores[h]]
                            if u_rivals:
                                st["undated_margin"] = float(undated_scores[h][g] - max(u_rivals))
                    else:
                        st["away_lift"], st["far_margin"], st["near_lift_other"] = None, None, None
                    if core["wrong_period"] and first in others and panel.dist[first][y] != 0 and complete \
                            and alpha[g] is not None:
                        nearest = max(complete, key=lambda q: (kernel[q], -abs(panel.dist[q][y])))
                        st.update(nearest=float(first == nearest), near1=float(abs(panel.dist[first][y]) == 1),
                                  strongest=float(first == max(complete, key=alpha.__getitem__)))
                    if core["wrong_period"] and chosen in others:
                        if complete and alpha[g] is not None and y in panel.S and chosen in panel.S[y]:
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
                        alternate = [fit.time_independent_support((h, other_form, q), exclude_year=y, window=window) for q in (g, w)]
                        if None in alternate:
                            continue
                        yield "other_form", dict(st, source=other_form,
                                                 other_form_gold_lift=other["scores"][g] - alternate[0],
                                                 other_form_answered_lift=other["scores"][w] - alternate[1],
                                                 other_form_gap=alternate[0] - alternate[1])
                pending.append((g, st))
            for q in panel.dist:
                own = [y for y, r in years.items() if r["G"] == [q] and r["cls"] in ("correct", "wrong_period")]
                refs = sorted(y for y, sc in panel.S.items() if q in sc and abs(panel.dist[q][y]) >= far)
                if len(refs) < 4 or not own:
                    continue
                ref = {y: panel.S[y] for y in refs[::2]}
                lift = [v for y in own if (v := panel.lift(q, y, score_ref=ref)) is not None]
                base = []
                for y in refs[1::2]:
                    sc = panel.S[y]
                    bystanders = [v for b, v in sc.items() if b != q and b not in panel.excluded[y]
                                  and abs(panel.dist[b][y]) >= far]
                    if bystanders:
                        base.append(sc[q] - np.mean(bystanders))
                if lift and base:
                    r = source_rows[h, f, own[0]]
                    yield "baseline", dict(study="support", model=r["model"], form=f, subject=subject[h],
                                           history=h, unit=f"{h}:{q}", arm="native", role="native", identity=q,
                                           known=q in witnesses, lift_split=float(np.mean(lift)),
                                           baseline_split=float(np.mean(base)))
        for g, st in pending:
            yield "state", dict(st, answered_known=(st["history"], g) in answered)


def baseline_estimates(rows, *, B, seed):
    for by, data in cells(rows):
        for known, cohort in data.groupby("known", sort=False):
            for field in ("lift_split", "baseline_split"):
                values = cohort.groupby("subject")[field].mean().astype(float).to_dict()
                yield subject_mean(f"lift_and_baseline/{field}", dict(by, known=bool(known)), values,
                                   n_rows=len(cohort), B=B, seed=seed)
        per = defaultdict(list)
        for _, group in data.groupby("history"):
            a, b = group.lift_split.astype(float), group.baseline_split.astype(float)
            if len(group) >= 4 and min(a.nunique(), b.nunique()) > 1:
                per[group.subject.iloc[0]].append(rank_correlation(a, b))
        yield subject_mean("lift_and_baseline/within_history", by, {k: np.mean(v) for k, v in per.items()},
                           n_rows=sum(map(len, per.values())), B=B, seed=seed, statistic="spearman")


def lift_tuning(holders, *, B, seed):
    single = holders.labels.map(lambda labels: len((labels or {}).get("applicable", [(labels or {})["gold"]] if (labels or {}).get("gold") else [])) == 1)
    data = holders[single].dropna(subset=["lift"]).copy()
    data["distance"] = data.distance.abs()
    tuned = data[data.distance.le(10)]
    for by, group in cells(pd.concat([tuned, tuned.assign(form="pooled")], ignore_index=True), ("model", "form", "distance")):
        by["distance"] = int(by["distance"])
        if by["distance"] == 0:
            group = group[group.eligible.eq(True)]
        subject = group.groupby("subject").lift.mean().astype(float).to_dict()
        yield subject_mean("relative_lifts/tuning", by, subject, n_rows=len(group), B=B, seed=seed)
    own_all = holders[single & holders.eligible.eq(True) & (holders.correct.eq(True) | holders.wrong_period.eq(True))]
    if not own_all.empty:
        keys = ["model", "form", "subject", "history", "identity"]
        elicited_flag = own_all.groupby(keys, sort=False)["correct"].any().rename("elicited")
        lifts = own_all.dropna(subset=["lift"]).groupby(keys, sort=False)["lift"].mean()
        per_holder = lifts.to_frame().join(elicited_flag).reset_index()
        for by, group in cells(per_holder, ("model", "form", "elicited")):
            by["elicited"] = bool(by["elicited"])
            subject = group.groupby("subject").lift.mean().astype(float).to_dict()
            yield subject_mean("relative_lifts/in_tenure_lift", by, subject, n_rows=len(group), B=B, seed=seed)


def outside_estimates(rows, *, B, seed):
    clean = rows[rows.role.eq("native") & rows.time.notna() & rows.missing.isna()].copy()
    if clean.empty:
        return
    clean["norm_text"] = clean.text.map(lambda s: re.sub(r"[^a-z0-9 ]", "", unicodedata.normalize(
        "NFKD", str(s or "").lower()).encode("ascii", "ignore").decode()).strip())
    for by, group in cells(clean):
        acc = defaultdict(lambda: defaultdict(list))
        for _, hist in group.groupby("history", sort=False):
            subject = hist.subject.iloc[0]
            ys = {int(r["time"]): r for r in hist.to_dict("records")}
            n = len(ys)
            n_correct = sum(r["relation"] == "asked" for r in ys.values())
            known = {(r["labels"] or {})["applicable"][0] if len((r["labels"] or {}).get("applicable") or []) == 1
                     else (r["labels"] or {}).get("gold") for r in ys.values() if r["relation"] == "asked"} - {None}
            outs = [y for y, r in ys.items() if r["relation"] in OUTSIDE_RELATIONS]
            if n >= 10:
                share = n_correct / n
                b = "zero" if n_correct == 0 else "0-.3" if share < .3 else ".3-.7" if share < .7 else ">=.7"
                acc[f"outside_rate/{b}"][subject].append(len(outs) / n)
            for y, r in ys.items():
                labels = r["labels"] or {}
                app = labels.get("applicable", [labels["gold"]] if labels.get("gold") else [])
                if len(app) != 1 or r["relation"] not in OUTSIDE_RELATIONS:
                    continue
                acc["valid_answered_elsewhere"][subject].append(float(app[0] in known))
                nb = ys.get(y + 1)
                if nb and nb["relation"] in OUTSIDE_RELATIONS:
                    acc["same_text_next_year"][subject].append(float(nb["norm_text"] == r["norm_text"]))
        for name, by_subject in acc.items():
            yield subject_mean(f"outside_history/{name}", by, {s: np.mean(v) for s, v in by_subject.items()},
                               n_rows=sum(map(len, by_subject.values())), B=B, seed=seed)



def estimates(rows, blocks, *, B, seed):
    out, units = [], []
    panels = pd.concat([rows, rows.assign(form="pooled")], ignore_index=True)
    for by, cell in cells(panels):
        model = by["model"]
        for block, spec in blocks.items():
            data = cell
            for col, wanted in spec.get("where", {}).items():
                data = data[data[col].notna()] if wanted == "defined" else data[data[col] == wanted]
            for name, column in spec["columns"].items():
                selected = data.dropna(subset=[column])
                if selected.empty:
                    continue
                cell_rng = np.random.default_rng(seeded_int(seed, block, name, model, by["form"], digits=16))
                key = f"{block}/{name}"
                if spec["statistic"] == "auroc":
                    selected = selected[selected.correct.eq(True) | selected.wrong_period.eq(True)]
                    if selected.wrong_period.nunique() < 2:
                        continue
                    factor = spec.get("direction", -1)
                    pairs = (selected.assign(score=selected[column].astype(float) * factor)
                             [["subject", "score", "wrong_period"]].to_dict("records"))
                    stat = cluster_auroc(pairs, "score", "wrong_period", cell_rng, draws=B)
                    for subject, group in pd.DataFrame(pairs).groupby("subject", sort=False):
                        units.append(dict(source=spec.get("source", "support"),
                                          estimand=spec.get("unit_estimands", {}).get(name, key), by=by, unit=subject,
                                          scores=group.score.tolist(), labels=group.wrong_period.astype(int).tolist()))
                else:
                    values = selected.groupby("subject", sort=False)[column].mean().astype(float)
                    stat = unit_bootstrap(values.to_dict(), cell_rng, B=B)
                out.append(estimate(key, by, spec["statistic"], stat.get("est"), (stat.get("lo"), stat.get("hi")),
                                    n_units=selected.subject.nunique(), n_rows=len(selected), unit="subject", B=B, seed=seed))
    return out, units


def joint(rows, models, *, B, seed, repeats, folds):
    data = rows[rows.correct.eq(True) | rows.wrong_period.eq(True)].dropna(subset=["ts", "gap", "boundary"])
    data = pd.concat([data, data.assign(form="pooled")], ignore_index=True)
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
            results.append(estimate(f"joint_support_model/{name}", by, "auroc_cv", point, (lo, hi),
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
            results.append(estimate("joint_support_model/recall_above_median_correct", by, "share", p_rec, (lo, hi),
                                    n_units=len(by_sub), n_rows=len(group), B=B, seed=seed))
        if "known" in group and group.known.notna().any():
            sub_df = group[group.correct.eq(True) | (group.wrong_period.eq(True) & group.known.eq(True))]
            yk = sub_df.wrong_period.to_numpy(int)
            if yk.sum() >= 5 and (yk == 0).sum() >= 5 and sub_df.subject.nunique() >= 2:
                for name in ("bd", "ts+gap+bd"):
                    if name in models:
                        kd = binary_cv(sub_df[list(models[name])].to_numpy(float), yk, sub_df.subject.to_numpy(),
                                       B=B, seed=seed, repeats=repeats, folds=folds)
                        point, lo, hi = interval(kd)
                        results.append(estimate(f"joint_support_model/known/{name}", by, "auroc_cv", point, (lo, hi),
                                                n_units=sub_df.subject.nunique(), n_rows=len(sub_df), B=B, seed=seed))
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
            results.append(estimate(f"joint_support_model/shapley_{p}", by, "share", point, (lo, hi),
                                    n_units=group.subject.nunique(), n_rows=len(group), B=B, seed=seed))
        if group.subject.nunique() >= folds and len(group) >= 50:
            fields = ["ts", "gap", "boundary"]
            original = group[fields].astype(float)
            mean = original.groupby(group.subject).transform("mean")
            design = pd.concat([(original - mean).add_suffix("_within"), mean.add_suffix("_between")], axis=1)
            design = design.reindex(columns=[f"{field}_{part}" for field in fields for part in ("within", "between")])
            X = ((design - design.mean()) / design.std(ddof=0).replace(0, 1)).to_numpy(float)
            coefficients = random_intercept(X, y, group.subject.to_numpy())
            results.extend(estimate(f"joint_support_model/{term}", by, "logit_coefficient", coeff,
                                    n_units=group.subject.nunique(), n_rows=len(group))
                           for term, coeff in zip(design.columns, coefficients))
    return results


def analyse(cfg, out):
    a = cfg.study
    extra_estimates = []
    if a.inputs.features:
        rows = read(a.inputs.features)
    else:
        built = defaultdict(list)
        timelines = read(a.inputs.timelines) if a.inputs.timelines else None
        raw_rows = read(a.inputs.rows)
        for kind, record in build_panel(raw_rows, read(a.inputs.scores, "scores"),
                                        far=a.far, window=a.window, timelines=timelines, witness_form=a.witness_form):
            built[kind].append(record)
        table.write(out / "rows.jsonl", built["holder"], "rows", HOLDER_COLUMNS)
        rows = pd.DataFrame(built["state"]) if built["state"] else raw_rows.iloc[:0].copy()
        extra_estimates.extend(outside_estimates(raw_rows, B=a.B, seed=a.seed))
        if built["baseline"]:
            extra_estimates.extend(baseline_estimates(pd.DataFrame(built["baseline"]), B=a.B, seed=a.seed))
        if built["holder"]:
            extra_estimates.extend(lift_tuning(pd.DataFrame(built["holder"]), B=a.B, seed=a.seed))
        if built["other_form"]:
            for _, selected in cells(pd.DataFrame(built["other_form"]), ("source",)):
                cross, _ = estimates(selected, a.cross_form, B=a.B, seed=a.seed)
                for r in cross:
                    r["by"]["source_form"] = selected.source.iloc[0]
                extra_estimates.extend(cross)
    for key in STATE_COLUMNS:
        if key not in rows:
            rows[key] = None
    if rows.empty:
        write(out, extra_estimates)
        return
    result, units = estimates(rows, a.blocks, B=a.B, seed=a.seed)
    result += joint(rows, a.models, B=a.B, seed=a.joint_seed, repeats=a.repeats, folds=a.folds)
    write(out, result + extra_estimates, units=units)


STAGES = {"analyse": analyse}
