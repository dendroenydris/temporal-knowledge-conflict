"""Context uptake as a function of the no-context support margin."""
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from src.core.table import score_bank
from src.core.stats import estimate_row, percentile_interval
from src.reanalysis.answer_inputs import AnswerInputs
from src.reanalysis.value_support import FAR, W, tenure_distance
from src.reanalysis.tables import analyse, cells, read


def subject_resamples(subjects, B, rng):
    units, index = np.unique(subjects, return_inverse=True)
    n = len(units)
    return index, np.vstack([np.arange(n), rng.integers(0, n, (B, n))])


def weights(subjects, B, seed):
    index, draws = subject_resamples(subjects, B, np.random.default_rng(seed))
    counts = np.zeros(draws.shape)
    np.add.at(counts, (np.arange(len(draws))[:, None], draws), 1)
    return counts[:, index]


def logit(X, y, weight, ridge):
    pos = weight > 0
    if np.unique(y[pos]).size < 2:
        return np.full(X.shape[1], np.nan)
    return LogisticRegression(C=1 / ridge, fit_intercept=False, solver="newton-cholesky", tol=1e-10,
                              max_iter=500).fit(X, y, sample_weight=weight).coef_[0]


def summarize(name, by, statistic, values, rows, **extra):
    return estimate_row(name, by, statistic, values[0], percentile_interval(np.asarray(values[1:], float)),
                    n_units=rows.subject.nunique(), n_rows=len(rows), unit="subject", **extra)


def rates(Y, W):
    den = W.sum(axis=1)
    return np.divide(W @ Y, den, out=np.full(len(W), np.nan), where=den > 0)


def terciles(values):
    return np.searchsorted(np.quantile(values, [1 / 3, 2 / 3]), values)


def adoption(rows, arms, *, B, seed, ridge, bandwidths, curve):
    out = []
    data = rows.dropna(subset=["adoption", "native_correct", "undated_margin", "margin"])
    data = data[data.arm.isin(arms)]
    pooled = data.assign(input_form=data.form, form="pooled")
    grid = []
    if not data.empty and curve:
        x_all = rows.drop_duplicates(["model", "form", "unit"]).margin.dropna().to_numpy(float)
        grid = np.linspace(*np.percentile(x_all, curve["percentiles"]), curve["points"])
    for by, group in cells(pd.concat([data.assign(input_form=data.form), pooled]), ("model", "form", "arm")):
        forms = sorted(group.input_form.unique())
        masks = [group.input_form.to_numpy() == f for f in forms]
        Y = group.adoption.to_numpy(float)
        W = weights(group.subject, B, seed)
        x = group.margin.to_numpy(float)
        z = np.zeros(len(x))
        tercile = np.zeros(len(x), int)
        location = []
        for m in masks:
            avg, sd = x[m].mean(), x[m].std() or 1.
            z[m] = (x[m] - avg) / sd
            location.append((avg, sd))
            tercile[m] = terciles(x[m])
        X = np.column_stack([np.ones(len(x)), *masks[1:], z])
        coef = np.array([logit(X, Y, w, ridge) for w in W])
        weights_by_form = np.array([m.mean() for m in masks])

        def predicted(x0):
            design = np.column_stack([np.ones(len(masks)), np.eye(len(masks))[:, 1:],
                                      [(x0 - avg) / sd for avg, sd in location]])
            return expit(coef @ design.T) @ weights_by_form

        out.append(summarize("equal_support", by, "logit_prediction", predicted(0), group))
        out.append(summarize("adoption_rate", by, "ratio", rates(Y, W), group))
        if by["form"] == "pooled" and len(grid):
            for x0 in grid:
                out.append(summarize("adoption_curve", dict(by, margin=float(x0)), "logit_prediction",
                                     predicted(x0), group))
            n = curve["bins"]
            bins = np.clip(np.searchsorted(np.quantile(x, np.linspace(0, 1, n + 1)), x, side="right") - 1, 0, n - 1)
            for i in np.unique(bins):
                m = bins == i
                out.append(estimate_row("adoption_bin", dict(by, bin=int(i + 1), margin=float(x[m].mean())), "ratio",
                                    float(Y[m].mean()), n_units=group.subject[m].nunique(), n_rows=int(m.sum())))
        for h in bandwidths:
            m = np.abs(x) < h
            out.append(summarize(f"local_{h}", by, "ratio", rates(Y[m], W[:, m]), group[m]))
        for i, name in enumerate(("low", "middle", "high")):
            m = tercile == i
            out.append(summarize(f"dated_margin_{name}", by, "ratio", rates(Y[m], W[:, m]), group[m]))
        for is_correct, name in ((True, "native_correct"), (False, "native_wrong")):
            m = group.native_correct.to_numpy() == is_correct
            out.append(summarize(name, by, "ratio", rates(Y[m], W[:, m]), group[m]))
        far = group.dropna(subset=["independent", "specific"])
        if len(far) < 30 or not .02 < far.adoption.astype(float).mean() < .98:
            continue
        predictors = far[["independent", "specific"]].astype(float)
        g = predictors.groupby(far.input_form)
        z = (predictors - g.transform("mean")) / g.transform("std", ddof=0).replace(0, 1)
        X = np.column_stack([np.ones(len(far)), *[far.input_form == f for f in forms[1:]], z])
        y = far.adoption.to_numpy(float)
        W = weights(far.subject, B, seed)
        logistic = np.array([logit(X, y, w, ridge) for w in W])
        lpm = np.array([np.linalg.lstsq(X * np.sqrt(w[:, None]), y * np.sqrt(w), rcond=None)[0] for w in W])
        for i, name in enumerate(z.columns):
            j = i - len(z.columns)
            out.append(summarize(name, by, "lpm_coefficient", lpm[:, j], far))
            out.append(summarize(f"logit_{name}", by, "logit_coefficient", logistic[:, j], far))
            raw = predictors[name].to_numpy(float)
            thirds = np.zeros(len(far), dtype=int)
            for form in forms:
                m = far.input_form.eq(form).to_numpy()
                if m.any():
                    thirds[m] = terciles(raw[m])
            low, high = thirds == 0, thirds == 2
            out.append(summarize(f"{name}_tercile_high_minus_low", by, "ratio",
                                 rates(y[high], W[:, high]) - rates(y[low], W[:, low]), far[low | high]))
    return out


def additivity(rows, arms, *, B, seed):
    out = []
    rng = np.random.default_rng(seed)
    data = pd.concat([rows.assign(input_form=rows.form), rows.assign(input_form=rows.form, form="pooled")])
    for by, group in cells(data):
        wide = group.drop_duplicates(["subject", "unit", "input_form", "arm"], keep="last").pivot(
            index=["subject", "unit", "input_form"], columns="arm", values="score_margin")
        if "native" not in wide:
            continue
        for arm in arms:
            if arm not in wide:
                continue
            pairs = wide[["native", arm]].dropna().reset_index()
            if len(pairs) < 2:
                continue
            x, y = pairs.native.to_numpy(float), pairs[arm].to_numpy(float)
            clusters, draws = subject_resamples(pairs.subject, B,
                                                rng if by["form"] == "pooled" else np.random.default_rng(seed))
            groups = [np.flatnonzero(clusters == i) for i in range(draws.shape[1])]

            def metrics(idx):
                u, v = x[idx], y[idx]
                shift = v - u
                low = u < np.median(u)
                if np.ptp(u) == 0:
                    slope, corr = np.nan, np.nan
                else:
                    slope = np.polyfit(u, v, 1)[0]
                    corr = np.corrcoef(u, v)[0, 1] if np.ptp(v) else np.nan
                return slope, shift.mean(), corr, shift[low].mean() if low.any() else np.nan, shift[~low].mean()

            values = np.array([metrics(np.concatenate([groups[i] for i in draw])) for draw in draws])
            for j, name in enumerate(("slope_on_native", "mean_shift", "correlation", "low_shift", "high_shift")):
                out.append(summarize(name, dict(by, arm=arm), "slope" if j == 0 else "mean",
                                     values[:, j], pairs))
    return out


def from_studies(rows, scores, answers):
    bank = score_bank(scores.dropna(subset=["value"]))
    native = {(r["model"], r["form"], r["unit"]): r for r in rows.to_dict("records") if r["arm"] == "native"}
    result, responses, features = [], [], {}
    for r in rows.to_dict("records"):
        if r["missing"]:
            continue
        m, h, f, year = r["model"], r["history"], r["form"], r["time"]
        labels = r["labels"] or {}
        a, w = labels.get("gold"), labels.get("earlier")
        if a is None or w is None:
            continue
        arm_scores = bank.get(r["row"], {})
        if {a, w} <= arm_scores.keys():
            responses.append(dict(r, score_margin=arm_scores[w] - arm_scores[a]))
        asserted = labels.get("asserted")
        if asserted is None:
            continue
        key = m, h, f, year, a, w
        if key not in features:
            dated, periods = answers.dated[m, h, f], answers.periods[m, h]
            margins = {y: s[a] - s[w] for y, row in dated.items() if not row["missing"] and not row.get("technical")
                       if {a, w} <= (s := answers.holder.get(row["row"], {})).keys()}
            refs = [v for y, v in margins.items() if abs(y - year) > W and periods.get(a) and periods.get(w)
                    and abs(tenure_distance(periods[a], y)) >= FAR and abs(tenure_distance(periods[w], y)) >= FAR]
            undated = answers.undated.get((m, h), {})
            pn = answers.full.get(undated.get("row"), {}) if not undated.get("missing") else {}
            margin = margins.get(year)
            independent = float(np.mean(refs)) if len(refs) >= 2 else None
            features[key] = dict(margin=margin, undated_margin=pn[a] - pn[w] if {a, w} <= pn.keys() else None,
                                 independent=independent,
                                 specific=margin - independent if None not in (margin, independent) else None)
        base = native.get((m, f, r["unit"]))
        correct = base.get("classification") == "A" if base and not base["missing"] else None
        result.append(dict(r, adoption=float(r["identity"] == asserted), native_correct=correct, **features[key]))
    return (pd.DataFrame(result, columns=[*rows, "adoption", "native_correct", "margin", "undated_margin",
                                        "independent", "specific"]),
            pd.DataFrame(responses, columns=[*rows, "score_margin"]))


@analyse
def analyse(cfg, result):
    a = cfg.study
    if a.inputs.rows:
        rows = read(a.inputs.rows)
        responses = read(a.inputs.responses) if a.inputs.responses else None
    else:
        answers = AnswerInputs(a.inputs.answers, a.inputs.answer_scores)
        rows, responses = from_studies(read(a.inputs.context), read(a.inputs.context_scores, "scores"), answers)
    estimates = adoption(rows, a.arms, B=a.B, seed=a.seed, ridge=a.ridge, bandwidths=a.bandwidths, curve=a.curve)
    if responses is not None and not responses.empty:
        estimates += additivity(responses, a.response_arms, B=a.response_B, seed=a.seed)
    result.rows.extend(estimates)


STAGES = {"analyse": analyse}
