"""Nested year probes with subject-disjoint training and held-out predictions."""
from __future__ import annotations

import numpy as np

from src.methods.probing import fit_affine, one_se_cv


def _circle(y, period):
    p = (2 * np.pi / period) * (y % period)
    return np.stack((np.cos(p), np.sin(p)), axis=-1)


def _encoding(year, method, domain):
    mid = domain[len(domain) // 2]
    year = np.asarray(year)
    value = ((year - mid) / 10)[:, None]
    if method == "digit":
        return np.concatenate((_circle(year, 10), _circle(year // 10, 10)), axis=1)
    if method == "helix":
        return np.concatenate((value, ((-1.) ** year)[:, None], *(_circle(year, p) for p in (5, 10, 100))), axis=1)
    return value if method == "ridge" else year.astype(float)[:, None]


def _discrete(pred, method, domain):
    if method == "digit":
        q = np.rint(np.arctan2(pred[:, [1, 3]], pred[:, [0, 2]]) * (10 / (2 * np.pi))).astype(int) % 10
        distance = np.abs(q[:, 1, None] - domain // 10 % 10)
        distance = np.minimum(distance, 10 - distance) + 10 * (q[:, 0, None] != domain % 10)
    elif method == "helix":
        points = _encoding(domain, method, domain)
        distance = (points ** 2).sum(axis=1) - 2 * pred @ points.T
    else:
        y = pred[:, 0] * 10 + domain[len(domain) // 2] if method == "ridge" else pred[:, 0]
        distance = np.abs(y[:, None] - domain)
    return domain[distance.argmin(axis=1)]


def nested_years(features, years, groups, subject, correct, methods, grids, domain):
    """Fit on correct examples outside each held-out group, tuning by leave-one-subject-out error."""
    years, groups, subject, correct = map(np.asarray, (years, groups, subject, correct))
    if len(set(zip(groups, subject))) != len(set(subject)):
        raise ValueError("a subject appears in more than one decoder group")
    # Row-span coordinates preserve distances and projections while avoiding repeated fits in residual-stream width.
    x = features - features.mean(axis=0)
    eig, vec = np.linalg.eigh(x @ x.T)
    keep = eig > eig[-1] * len(eig) * np.finfo(float).eps
    x = vec[:, keep] * np.sqrt(eig[keep])
    result = {m: np.full(len(years), np.nan) for m in methods}
    for group in np.unique(groups):
        tr, te = correct & (groups != group), groups == group
        subjects, counts = np.unique(subject[tr], return_counts=True)
        if len(subjects) < 3 or not x.shape[1]:
            continue
        cap = min(x.shape[1], tr.sum() - counts.max() - 2)
        for method in methods:
            ridge = method in ("ridge", "digit", "helix")
            grid = grids.get(method, grids["ridge"])
            grid = list(grid) if ridge else [k for k in grid if k <= cap]
            if not grid:
                continue
            def fit(X, y, parameter):
                if ridge:
                    alpha = parameter * np.square(X - X.mean(0)).sum() / len(X)
                    return fit_affine(X, y, "ridge", alpha=alpha)
                return fit_affine(X, y, method, k=parameter)

            target = _encoding(years[tr], method, domain)
            parts = np.split(target, 2, axis=1) if method == "digit" else [target]
            predictions = []
            for part in parts:
                y = part if ridge else part[:, 0]
                parameter, _ = one_se_cv(x[tr], y, subject[tr], fit, grid, min_train=2)
                model = fit(x[tr], y, parameter)
                predictions.append(model.predict(x[te]).reshape(te.sum(), -1) if model else
                                   np.broadcast_to(part.mean(axis=0), (te.sum(), part.shape[1])))
            result[method][te] = _discrete(np.concatenate(predictions, axis=1), method, domain)
    return result
