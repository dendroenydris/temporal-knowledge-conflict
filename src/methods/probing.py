"""Subject-held-out decoders, residual calibration and geometry of model states."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge

from src.utils.formats import dumps, read_json

REL_GRID = (300.0, 100.0, 30.0, 10.0, 3.0, 1.0, 0.3, 0.0)
PCA_GRID = (1, 2, 3, 5, 8, 16)
PLS_GRID = (1, 2, 3)
MIN_FIT = 6
MIN_CV = 12


@dataclass(frozen=True)
class AffineDecoder:
    """Affine map y_hat = X @ coef + intercept (compatible with vector form [coef, intercept])."""
    coef: np.ndarray
    intercept: float | np.ndarray
    method: str = "ridge"
    hyper: dict = field(default_factory=dict)

    def predict(self, X: np.ndarray) -> np.ndarray:
        A = np.atleast_2d(np.asarray(X, float))
        return A @ self.coef + self.intercept

    def to_vector(self) -> np.ndarray:
        return np.concatenate([self.coef, [self.intercept]])

    @classmethod
    def from_vector(cls, w: np.ndarray, method: str = "ridge", hyper: dict | None = None) -> "AffineDecoder":
        w = np.asarray(w, float)
        return cls(coef=w[:-1], intercept=float(w[-1]), method=method, hyper=hyper or {})


def fit_affine(X: np.ndarray, y: np.ndarray, method: str = "ridge", *, alpha: float = 0.0,
               k: int | None = None) -> AffineDecoder | None:
    """Fit one affine decoder (`ridge`, `ols`, `pca`, `pls`); None with fewer than 2 rows or degenerate PLS."""
    X = np.atleast_2d(np.asarray(X, float))
    y = np.asarray(y, float)
    n, d = X.shape
    if X.ndim != 2 or n < 2 or n != len(y):
        return None
    if method in ("ridge", "ols"):
        if method == "ols" or alpha <= 0:
            if k is not None:
                return fit_affine(X, y, "pca", alpha=0.0, k=k)
            # minimum-norm least squares on [X, 1] (the intercept is in the norm when rows < features)
            w = np.linalg.lstsq(np.c_[X, np.ones(n)], y, rcond=None)[0]
            return AffineDecoder(w[:-1], w[-1], method, {"alpha": 0.0})
        reg = Ridge(alpha=float(alpha), fit_intercept=True, solver="auto").fit(X, y)
        coef = reg.coef_.reshape(y.shape[1], d).T if y.ndim == 2 else reg.coef_
        return AffineDecoder(coef.astype(float), reg.intercept_, "ridge", {"alpha": float(alpha)})
    if method == "pca":
        ke = max(1, min(int(k or 1), n - 1, d))
        pca = PCA(n_components=ke, svd_solver="full").fit(X)
        Z = pca.transform(X)
        reg = (Ridge(alpha=float(alpha), fit_intercept=True).fit(Z, y)
               if alpha > 0 else LinearRegression(fit_intercept=True).fit(Z, y))
        beta = pca.components_.T @ reg.coef_
        return AffineDecoder(beta.astype(float), float(reg.intercept_ - pca.mean_ @ beta), "pca",
                             {"k": ke, "alpha": float(alpha)})
    if method == "pls":
        ke = max(1, min(int(k or 1), n - 1, d))
        if np.linalg.norm((X - X.mean(0)).T @ (y - y.mean())) < 1e-12:
            return None
        pls = PLSRegression(n_components=ke, scale=False, max_iter=500).fit(X, y)
        beta = np.asarray(pls.coef_, float).ravel()
        return AffineDecoder(beta, float(y.mean() - X.mean(0) @ beta), "pls", {"k": ke})
    raise ValueError(f"unknown decoder method: {method}")


def one_se_cv(X: np.ndarray, y: np.ndarray, subjects: Sequence, fit_fn: Callable, candidates: Sequence,
              min_train: int = MIN_FIT) -> tuple[object, dict]:
    """Leave-one-subject-out CV MSE per candidate (most regularised first); returns (first candidate within 1 SE of
    the minimum MSE, table)."""
    subjects = np.asarray(subjects)
    table = {}
    for c in candidates:
        per = []
        for s in sorted(set(subjects.tolist())):
            m = subjects != s
            if m.sum() < min_train or (~m).sum() == 0:
                continue
            dec = fit_fn(X[m], y[m], c)
            if dec is None:
                continue
            per.append(float(np.mean((dec.predict(X[~m]) - y[~m]) ** 2)))
        se = float(np.std(per, ddof=1) / np.sqrt(len(per))) if len(per) > 1 else None
        table[c] = {"cv_mse": float(np.mean(per)) if per else None, "cv_se": se, "n_subjects": len(per)}
    valid = {c: v for c, v in table.items() if v["cv_mse"] is not None}
    if not valid:
        return candidates[-1], table
    best = min(valid, key=lambda c: valid[c]["cv_mse"])
    limit = valid[best]["cv_mse"] + (valid[best]["cv_se"] or 0.0)
    return next(c for c in candidates if c in valid and valid[c]["cv_mse"] <= limit), table


def select_hyperparameter(X: np.ndarray, y: np.ndarray, subjects: Sequence, method: str = "ridge", *,
                          rel_grid: Sequence[float] = REL_GRID, k_grid: Sequence[int] | None = None,
                          max_k: int | None = None, min_train: int = MIN_FIT) -> tuple[dict, dict]:
    """Choose alpha (for `ridge`, scaled by trace(Xc'Xc)/n) or k (for `pca`/`pls`) by LOSO 1-SE CV."""
    X, y = np.atleast_2d(np.asarray(X, float)), np.asarray(y, float)
    if method == "ols":
        return {"alpha": 0.0}, {}
    if method == "ridge":
        if len(X) < MIN_CV:
            return {"alpha": 0.0}, {}
        xc = X - X.mean(0)
        scale = float(np.sum(xc * xc) / max(1, len(X)))
        alphas = [r * scale for r in rel_grid]
        a, tbl = one_se_cv(X, y, subjects, lambda Xt, yt, v: fit_affine(Xt, yt, "ridge", alpha=v), alphas, min_train)
        return {"alpha": float(a)}, tbl
    grid = list(k_grid or (PCA_GRID if method == "pca" else PLS_GRID))
    if len(X) < MIN_CV:
        return {"k": 1}, {}
    cap = min(len(X) - 2, max_k if max_k is not None else len(X) - 2)
    grid = [k for k in grid if k <= cap] or [1]
    k, tbl = one_se_cv(X, y, subjects, lambda Xt, yt, v: fit_affine(Xt, yt, method, k=v), grid, min_train)
    return {"k": int(k)}, tbl


def calibrate_linear(y_true: Sequence[float], y_hat: Sequence[float], min_rows: int = MIN_FIT) -> tuple[float, float] | None:
    """(slope, intercept) of OLS of (y_hat - y_true) on y_true; None below `min_rows`."""
    yt, yh = np.asarray(y_true, float), np.asarray(y_hat, float)
    if len(yt) < min_rows or np.ptp(yt) == 0:
        return None
    reg = LinearRegression(fit_intercept=True).fit(yt[:, None], yh - yt)
    return float(reg.coef_[0]), float(reg.intercept_)


def calibrated_offset(y_true: float, y_hat: float, cal: tuple[float, float] | None) -> float:
    b = (cal[0] * y_true + cal[1]) if cal is not None else 0.0
    return float(y_hat - b - y_true)


class RoutedDecoder:
    """Fold-routed affine decoders: each subject in fold 0 or 1 is decoded by the other fold's model.
    Unseen subjects (fold 2) take the mean of both folds. Decoding checks for subject leakage."""

    def __init__(self, models: dict[str, dict[int, AffineDecoder]], folds: dict[str, int],
                 calibrations: dict[str, tuple[float, float]] | None = None,
                 train_subjects: dict[str, dict[int, set[str]]] | None = None,
                 layers: Sequence[int] = ()):
        self.models = models
        self.folds = {str(k): int(v) for k, v in folds.items()}
        self.calibrations = calibrations or {}
        self.train_subjects = train_subjects or {}
        self.layers = list(layers)

    def fold(self, subject: str) -> int:
        return self.folds.get(subject, 2)

    @staticmethod
    def route(fold: int) -> list[int]:
        return [1 - fold] if fold in (0, 1) else [0, 1]

    def decode(self, subject: str, features_by_fold: Callable[[int], np.ndarray | None], form: str = "P1",
               year: float | None = None) -> tuple[float | None, float | None, str]:
        """(y_hat, o_tilde, decoder_form); raises on subject leakage."""
        dt = form if form in self.models else "P1"
        if dt not in self.models:
            return None, None, dt
        routed = self.route(self.fold(subject))
        tr = self.train_subjects.get(dt, {})
        if any(subject in tr.get(f, ()) for f in routed):
            raise ValueError(f"decoder subject leakage: {subject}")
        preds = []
        for f in routed:
            dec = self.models[dt].get(f)
            x = features_by_fold(f) if dec is not None else None
            if x is None:
                return None, None, dt
            preds.append(float(dec.predict(x)[0]))
        yh = float(np.mean(preds))
        ot = calibrated_offset(year, yh, self.calibrations.get(dt)) if year is not None else None
        return yh, ot, dt

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        arrays, templates = {}, {}
        for form, by_fold in self.models.items():
            for f, dec in by_fold.items():
                arrays[f"{form}|f{f}"] = dec.to_vector()
            cal = self.calibrations.get(form)
            templates[form] = {
                "alpha_by_fold": {str(f): dec.hyper.get("alpha") for f, dec in by_fold.items()},
                "calibration": ({"slope": cal[0], "intercept": cal[1]} if cal is not None else None),
                "train_subjects": {str(f): sorted(s) for f, s in self.train_subjects.get(form, {}).items()},
            }
        np.savez(directory / "coefficients.npz", **arrays)
        (directory / "decoder.json").write_text(dumps({"layers": self.layers, "folds": self.folds, "templates": templates}, indent=1))

    @classmethod
    def load(cls, directory: Path) -> "RoutedDecoder":
        directory = Path(directory)
        meta = read_json(directory / "decoder.json")
        z = np.load(directory / "coefficients.npz")
        models, cals, train = {}, {}, {}
        for form, info in meta.get("templates", {}).items():
            if not info.get("calibration"):
                continue
            alphas = info.get("alpha_by_fold") or {}
            models[form] = {f: AffineDecoder.from_vector(z[f"{form}|f{f}"], "ridge", {"alpha": alphas.get(str(f))})
                            for f in (0, 1) if f"{form}|f{f}" in z.files}
            cal = info["calibration"]
            cals[form] = (float(cal["slope"]), float(cal["intercept"]))
            train[form] = {int(f): set(ss) for f, ss in (info.get("train_subjects") or {}).items()}
        return cls(models, meta.get("folds") or {}, cals, train, meta.get("layers") or ())


def fit_probe(X: np.ndarray, y: Sequence, groups: Sequence, *, continuous: bool = False, lam: float = 1.0,
              X_eval: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Cross-fitted standardised ridge probe across held-out `groups` (one fold per distinct group).
    Continuous target -> (predictions [n], None); discrete target -> (predicted labels [n], score matrix [n, C])."""
    X = np.asarray(X, float)
    Xe = X if X_eval is None else np.asarray(X_eval, float)
    groups = np.asarray(groups)
    y_arr = np.asarray(y, float if continuous else object)
    classes = [] if continuous else sorted(set(y_arr.tolist()))
    scores = None if continuous else np.full((len(X), len(classes)), np.nan)
    preds = np.full(len(X), np.nan) if continuous else np.empty(len(X), dtype=object)
    for g in sorted(set(groups.tolist())):
        tr, te = groups != g, groups == g
        if tr.sum() < 4 or not te.any():
            continue
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        seen = [] if continuous else sorted(set(y_arr[tr].tolist()))
        Y = y_arr[tr] if continuous else np.array([[float(v == c) for c in seen] for v in y_arr[tr]])
        reg = Ridge(alpha=float(lam), fit_intercept=True).fit((X[tr] - mu) / sd, Y)
        S = np.asarray(reg.predict((Xe[te] - mu) / sd), float)
        if continuous:
            preds[te] = S
            continue
        S = S[:, None] if S.ndim == 1 else S
        preds[te] = [seen[int(i)] for i in np.argmax(S, axis=1)]
        if len(seen) == len(classes):
            scores[te] = S
    return preds, scores


def mahalanobis_region(X_fit: np.ndarray, X_cal: np.ndarray, X_eval: np.ndarray,
                       shrink: float = 0.1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shrinkage Mahalanobis distance of `X_eval` to `X_fit`, indicator of <= 95th percentile on `X_cal`, and nearest
    Euclidean distance to `X_fit`."""
    Xf, Xc, Xe = (np.atleast_2d(np.asarray(a, float)) for a in (X_fit, X_cal, X_eval))
    mu, C = Xf.mean(0), np.cov(Xf, rowvar=False)
    C = np.atleast_2d(C)
    C = (1.0 - shrink) * C + shrink * np.eye(len(mu)) * np.trace(C) / max(1, len(mu))
    P = np.linalg.pinv(C)

    def dist(A):
        D = A - mu
        return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", D, P, D, optimize=True), 0.0))
    radius = float(np.quantile(dist(Xc), 0.95))
    md = dist(Xe)
    e = np.sqrt(np.maximum((Xe ** 2).sum(1)[:, None] + (Xf ** 2).sum(1)[None] - 2.0 * (Xe @ Xf.T), 0.0)).min(1)
    return md, (md <= radius).astype(float), e


def grouped_cv_proba(X, y, fold, estimator, *, weights=None):
    """Out-of-fold class probabilities, aligned to sorted classes."""
    from sklearn.base import clone
    from sklearn.model_selection import PredefinedSplit

    y, fold = np.asarray(y), np.asarray(fold)
    classes = np.unique(y)
    p = np.full((len(y), len(classes)), np.nan)
    for tr, te in PredefinedSplit(fold).split():
        labels = np.unique(y[tr])
        if not len(labels):
            continue
        w = None if weights is None else weights[tr]
        if X.shape[1] == 0 or len(labels) == 1:
            p[te] = [np.average(y[tr] == c, weights=w) for c in classes]
            continue
        fit = clone(estimator).fit(X[tr], y[tr], **({"logit__sample_weight": w} if w is not None else {}))
        p[te] = 0
        p[np.ix_(te, np.searchsorted(classes, fit.classes_))] = fit.predict_proba(X[te])
    return classes, p


def frame_features(vectors_by_layer: dict[int, np.ndarray], bases: dict[int, np.ndarray] | None,
                   layers: Sequence[int]) -> np.ndarray | None:
    """Concatenated frame coordinates across `layers` for one state's per-layer read-position means."""
    if bases is None or any(l not in vectors_by_layer or l not in bases for l in layers):
        return None
    return np.concatenate([np.asarray(vectors_by_layer[l], float) @ np.asarray(bases[l], float).T for l in layers])


def raw_band_features(vectors_by_layer: dict[int, np.ndarray], layers: Sequence[int]) -> np.ndarray | None:
    """Band-averaged raw read-position mean across `layers`."""
    if any(l not in vectors_by_layer for l in layers):
        return None
    return np.mean([np.asarray(vectors_by_layer[l], float) for l in layers], axis=0)
