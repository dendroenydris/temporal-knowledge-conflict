"""Read study tables and write reanalysis estimates."""
from functools import wraps
from pathlib import Path

from omegaconf import OmegaConf

import numpy as np

from src.core import table
from src.core.stats import bootstrap_unit_weights, divide, estimate, estimate_row, percentile_interval


def read(path, kind="rows"):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    return table.read(path, kind)


def cells(rows, columns=("model", "form")):
    for key, frame in rows.groupby(list(columns), sort=False, dropna=False):
        yield dict(zip(columns, key)), frame


def config(node):
    return OmegaConf.to_container(node, resolve=True)


def analyse(prepare):
    @wraps(prepare)
    def stage(cfg, out):
        results = Estimates(cfg.study.B, cfg.study.seed, out)
        prepare(cfg, results)
        table.write_estimates(out, results.rows, results.units, results.extra)
    return stage


class Estimates:
    def __init__(self, B, seed, out=None):
        self.B, self.seed = B, seed
        self.rows, self.units, self.extra, self.out = [], [], None, out

    def add(self, rows, specs, scores=None, *, seed=None, by=None, run=None, single_interval=True, keep_units=True):
        estimates, units = estimate(rows, scores, specs, B=self.B,
                                    seed=self.seed if seed is None else seed, run=run)
        if by:
            for r in estimates + units:
                r["by"].update(by)
        if not single_interval:
            for r in estimates:
                if r["n_units"] == 1:
                    r.update(lo=None, hi=None)
        self.rows.extend(estimates)
        if keep_units:
            self.units.extend(units)
        return units


def subject_weights(subjects, B, seed, strata=None):
    labels, index = np.unique(subjects, return_inverse=True)
    weights = bootstrap_unit_weights([None] * len(labels) if strata is None else strata, B, np.random.default_rng(seed))
    return labels, index, weights


def subject_draws(per, W, subjects):
    aligned = per.reindex(subjects).to_numpy(float)
    return divide(W @ np.nan_to_num(aligned, nan=0.), W @ np.isfinite(aligned).astype(float))


def sampled(name, by, statistic, draws, **meta):
    return estimate_row(name, by, statistic, draws[0], percentile_interval(draws[1:]), unit="subject", **meta)
