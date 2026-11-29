"""Subject-held-out predictions and clustered intervals for fitted models."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.core.stats import clustered_auroc_draws, estimate_row, percentile_interval, unit_bootstrap


def subject_splits(subject, *, repeats, folds, seed):
    """Repeated holdout masks with one fold per subject."""
    subjects, index = np.unique(subject, return_inverse=True)
    folds = min(len(subjects), folds)
    if folds < 2:
        return
    rng = np.random.default_rng(seed)
    positions = np.arange(len(subjects)) % folds
    for _ in range(repeats):
        assignment = np.empty(len(subjects), int)
        assignment[rng.permutation(len(subjects))] = positions
        yield assignment[index]


def grouped_scores(X, y, subject, *, repeats, folds, seed, c=np.inf):
    classes = np.unique(y)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000, tol=1e-9))
    for part in subject_splits(subject, repeats=repeats, folds=folds, seed=seed):
        probabilities = np.zeros((len(y), len(classes)))
        for f in np.unique(part):
            test = part == f
            target = y[~test]
            if X.shape[1] and np.unique(target).size >= 2:
                model.fit(X[~test], target)
                indices = np.searchsorted(classes, model.classes_)
                probabilities[np.ix_(test, indices)] = model.predict_proba(X[test])
            else:
                probabilities[test] = (target[:, None] == classes).mean(axis=0)
        yield classes, probabilities


def auc_samples(scores, y, subjects, *, B, seed, population=None):
    if np.unique(y).size < 2 or len(set(subjects)) < 2 or not scores:
        return np.full(B + 1, np.nan)
    pop = subjects if population is None else population
    points, draws = zip(*(clustered_auroc_draws(s, y, subjects, pop, np.random.default_rng(seed), B=B) for s in scores))
    return np.r_[np.mean(points), np.mean(draws, axis=0)]


def auc_interval(scores, y, subjects, *, B, seed, population=None):
    return interval(auc_samples(scores, y, subjects, B=B, seed=seed, population=population))


def interval(samples):
    return samples[0], *percentile_interval(samples[1:])


def subject_mean(name, by, values, *, n_rows, B, seed, statistic="mean"):
    stat = unit_bootstrap(values, np.random.default_rng(seed), B=B)
    return estimate_row(name, by, statistic, stat["est"], (stat["lo"], stat["hi"]), n_units=stat["n"], n_rows=n_rows)


def binary_cv_scores(X, y, subjects, *, B, seed, repeats, folds):
    if np.unique(y).size < 2:
        return np.full(B + 1, np.nan), []
    scores = [p[:, 1] for _, p in grouped_scores(X, y, subjects, repeats=repeats, folds=folds, seed=seed + 1)]
    return auc_samples(scores, y, subjects, B=B, seed=seed), scores


def binary_cv(X, y, subjects, *, B, seed, repeats, folds):
    return binary_cv_scores(X, y, subjects, B=B, seed=seed, repeats=repeats, folds=folds)[0]


def random_intercept(X, y, subject):
    """Marginal logistic likelihood by Gauss-Hermite quadrature."""
    _, cluster = np.unique(subject, return_inverse=True)
    n = int(cluster.max()) + 1
    nodes, weights = np.polynomial.hermite.hermgauss(15)
    log_weight = np.log(weights / np.sqrt(np.pi))
    X = np.column_stack([np.ones(len(y)), X])

    def loss(parameters):
        loc = X @ parameters[:-1]
        scale = np.sqrt(2) * np.exp(parameters[-1])
        values = [np.bincount(cluster, y * eta - np.logaddexp(0, eta), minlength=n)
                  for eta in loc[None, :] + scale * nodes[:, None]]
        return -logsumexp(np.asarray(values) + log_weight[:, None], axis=0).sum()

    result = minimize(loss, np.zeros(X.shape[1] + 1), method="L-BFGS-B", options={"maxiter": 500})
    empty = np.full(X.shape[1] - 1, np.nan)
    if not result.success:
        return empty, empty
    x = result.x
    h = 1e-3
    steps = np.eye(len(x)) * h
    H = np.array([[(loss(x + a + b) - loss(x + a - b) - loss(x - a + b) + loss(x - a - b)) / (4 * h * h)
                   for b in steps] for a in steps])
    try:
        variance = np.diag(np.linalg.inv(H))[1:-1]
    except np.linalg.LinAlgError:
        return x[1:-1], empty
    return x[1:-1], np.sqrt(np.where(variance >= 0, variance, np.nan))
