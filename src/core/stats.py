"""Estimands: declared contrasts over the rows table, estimated with a percentile bootstrap over resampling units;
each statistic draws with a seed derived from the config seed, the estimand, the cell and the model."""
from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats as sps
from statsmodels.stats.proportion import proportion_confint

from src.core.outcomes import compute
from src.utils.hashing import seeded_key

B_DEFAULT = 10_000
SEED_DEFAULT = 20261023

WHERE: dict[str, Callable[[pd.DataFrame], pd.Series]] = {}   # named row predicates
STATISTICS: dict[str, Callable] = {}       # per cell: (rows, scores, e, cell, B, seed) -> (estimate, lo, hi, n_units, n_rows, n_missing, unit records)
TABLE_STATISTICS: dict[str, Callable] = {}  # all cells at once: (rows, scores, e, B, seed, run) -> (estimates, unit records)
Z_80_95 = float(sps.norm.ppf(0.975) + sps.norm.ppf(0.80))


def where(fn):
    WHERE[fn.__name__] = fn
    return fn


def statistic(fn):
    STATISTICS[fn.__name__] = fn
    return fn


def table_statistic(fn):
    TABLE_STATISTICS[fn.__name__] = fn
    return fn


@dataclass(frozen=True)
class Estimand:
    name: str
    value: str | dict | list                     # outcome spec; did with two values: [v1, v2]
    statistic: str = "mean"                      # a name in STATISTICS or TABLE_STATISTICS
    arm: str | dict | list | None = None         # arm name or column equalities; None: native rows
    against: str | dict | list | None = None     # "native" | "control:<kind>" | an arm; did: one per arm
    by: tuple[str, ...] = ()
    where: str | dict | list | None = None       # named predicates or rows sharing keys with an arm selector
    unit: str = "subject"                        # resampled column
    within: tuple[str, ...] = ()                 # groups averaged between the sampling unit and `unit`
    covariate: str | dict | list | None = None   # weighted_auroc: the predictor (two: a paired difference); slope, r2: the second variable
    params: dict = field(default_factory=dict)
    denominator: dict | None = None              # ratio: {arm, against, value, paired} of the denominator (default: the estimand's)

    seed_name: str | None = None  # preserve bootstrap draws when a published estimate is renamed

    @classmethod
    def of(cls, d: dict) -> "Estimand":
        d = dict(d)
        for k in ("by", "within"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)


def _seed(seed: int, *parts) -> int:
    return int.from_bytes(bytes.fromhex(seeded_key(seed, *parts))[:8], "little")


# ---- rows and units ----

def select(rows: pd.DataFrame, arm, base: str | None = None) -> pd.DataFrame:
    """Rows of an arm selector: None the native rows, a name, or column equalities; `against` forms are resolved
    relative to the arm (`base`): "native", "control:<kind>" (the controls of that kind of the base arm)."""
    if arm is None or arm == "native":
        return rows[rows["arm"] == "native"]
    if isinstance(arm, str) and arm.startswith("control:"):
        sel = dict(base) if isinstance(base, dict) else {"arm": base}
        sel["control_of"], sel["control_kind"] = sel.pop("arm"), arm.split(":", 1)[1]
        return select(rows, sel)
    sel = {"arm": arm} if isinstance(arm, str) else dict(arm)
    m = pd.Series(True, index=rows.index)
    for c, v in sel.items():
        col = rows[c] if c in rows else pd.Series(None, index=rows.index, dtype=object)   # a column no row carries
        m &= col.isin(v) if isinstance(v, list) else col == v
    return rows[m]


def _sel(arm) -> dict:
    return dict(arm) if isinstance(arm, dict) else {"arm": arm or "native"}


def _in_cell(rows: pd.DataFrame, cell: dict) -> pd.DataFrame:
    """Rows meeting every cell column; rows without the column belong to every cell."""
    m = pd.Series(True, index=rows.index)
    for c, x in cell.items():
        m &= (rows[c] == x) | rows[c].isna()
    return rows[m]


def cell_rows(rows: pd.DataFrame, sel, cell: dict, of=False) -> pd.DataFrame:
    """Rows of selector `sel` in `cell`: on the arm side the cell overrides the selector; on the reference side (`of`:
    the arm) "control:<kind>" the arm's controls in the cell, else the selector's rows in the cell columns it allows."""
    if of is False:
        return select(rows, {**_sel(sel), **cell})
    if str(sel).startswith("control:"):
        return select(rows, sel, {**_sel(of), **cell})
    own = _sel(sel)
    keep = {c: x for c, x in cell.items() if ((x in own[c]) if isinstance(own.get(c), list) else own.get(c, x) == x)}
    return _in_cell(select(rows, sel), keep)


def unit_values(rows: pd.DataFrame, v: pd.Series, e: Estimand) -> pd.DataFrame:
    """[model, form, unit, group columns, resampled unit, value]: the mean over the rows of each sampling unit; a unit
    is one (model, form, unit), so rows concatenated across models and forms keep their units apart."""
    keys = list(dict.fromkeys(["model", "form", "unit", *e.within, e.unit]))
    d = rows.reindex(columns=keys).fillna("").assign(value=v.loc[rows.index]).dropna(subset=["value"])
    return d.groupby(keys, dropna=False, sort=True)["value"].mean().reset_index()


def to_resampled(d: pd.DataFrame, e: Estimand) -> pd.Series:
    for g in e.within:
        d = d.groupby([g, e.unit], sort=True)["value"].mean().reset_index()
    return d.groupby(e.unit, sort=True)["value"].mean()


def paired(a: pd.DataFrame, b: pd.DataFrame, e: Estimand) -> pd.DataFrame:
    """a - b on common sampling units; reference units without a resampled unit belong to every resampled unit."""
    keys = [k for k in a.columns if k != "value"]
    if e.unit in keys and b[e.unit].eq("").any():
        shared = b[b[e.unit].eq("")].drop(columns=e.unit).merge(a[[e.unit]].drop_duplicates(), how="cross")
        b = pd.concat([b[b[e.unit].ne("")], shared], ignore_index=True)
    m = a.merge(b, on=keys, suffixes=("", "_b"))
    return m.assign(value=m["value"] - m["value_b"]).drop(columns="value_b")


def paired_units(rows, scores, e, arm, against, value, cell):
    """(sampling-unit values of arm - against, or of the arm alone; rows read; rows without a value)."""
    a = cell_rows(rows, arm, cell)
    va = compute(a, scores, value)
    ua = unit_values(a, va, e)
    if against is None:
        return ua, len(a), int(va.isna().sum())
    b = cell_rows(rows, against, cell, of=arm)
    vb = compute(b, scores, value) if len(b) else pd.Series(dtype=float)
    return paired(ua, unit_values(b, vb, e), e), len(a) + len(b), int(va.isna().sum() + vb.isna().sum())


def _per_unit(rows, scores, e, sel, cell, of=False) -> tuple[pd.Series, int, int]:
    """Resampled-unit values of a selector, or of the difference [pos, neg] of two on common units; with
    params["pair_against"], of the selector minus that arm on common sampling units."""
    if isinstance(sel, list):
        (a1, n1, m1), (a2, n2, m2) = (_per_unit(rows, scores, e, s, cell, of) for s in sel)
        common = a1.index.intersection(a2.index)
        return a1.loc[common] - a2.loc[common], n1 + n2, m1 + m2
    if of is not False and not e.params.get("pair_against"):
        r = cell_rows(rows, sel, cell, of=of)
        if not len(r):
            return pd.Series(dtype=float), 0, 0
        v = compute(r, scores, e.value)
        return to_resampled(unit_values(r, v, e), e), len(r), int(v.isna().sum())
    d, n_r, n_m = paired_units(rows, scores, e, sel, e.params.get("pair_against"), e.value, cell)
    return to_resampled(d, e), n_r, n_m


def _records(e, cell, per: pd.Series, **extra) -> list[dict]:
    return [{"estimand": e.name, "by": cell, "unit": str(u), "value": float(x), **extra} for u, x in per.items()]


def _resample(rng, n, B, strata=None):
    """[B, n] unit indices drawn with replacement (within each stratum)."""
    if strata is None:
        return rng.integers(0, n, (B, n))
    st, out = np.asarray(strata, dtype=object), np.empty((B, n), int)
    for s in dict.fromkeys(st.tolist()):
        ix = np.flatnonzero(st == s)
        out[:, ix] = ix[rng.integers(0, len(ix), (B, len(ix)))]
    return out


def percentile_interval(draws, bounds=(0.025, 0.975)):
    valid = draws[np.isfinite(draws)]
    return tuple(float(v) for v in np.quantile(valid, bounds)) if valid.size else (None, None)


def bootstrap_unit_weights(groups, B, rng):
    """Full-sample weights followed by multinomial resamples within unit groups."""
    groups = list(groups)
    W = np.ones((B + 1, len(groups)))
    indices = defaultdict(list)
    for i, g in enumerate(groups):
        indices[g].append(i)
    _multinomial_weights(W[1:], indices.values(), rng)
    return W


def _multinomial_weights(W, indices, rng):
    for ix in indices:
        W[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), size=len(W))
    return W


def divide(num, den, *, positive=False):
    """A missing ratio for a zero (or, when requested, nonpositive) denominator."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0 if positive else den != 0, np.divide(num, den), np.nan)


def bootstrap_ratios(parts, B, seed, floor=0):
    """Full-sample and paired bootstrap ratios from adjacent (numerator, denominator) columns, one row per unit."""
    W = bootstrap_unit_weights([None] * len(parts), B, np.random.default_rng(seed))
    sums = W @ np.asarray(parts, dtype=float)
    num, den = sums[:, ::2], sums[:, 1::2]
    return np.where(abs(den) >= floor * len(parts), divide(num, den), np.nan)


def percentile_boot(values, B: int, rng, *, weights=None, strata=None, stat=None):
    """(estimate, lo, hi, [B] draws) of the (weighted) mean of one value per unit, or of stat(values), with a 95%
    percentile interval over unit resamples (within `strata`); `rng` a Generator or a seed. None without units."""
    v = np.asarray(values, dtype=float)
    if not v.size:
        return None, None, None, np.empty(0)
    picks = _resample(rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng), v.size, B, strata)
    if stat is not None:
        est, draws = stat(v), np.array([stat(v[i]) for i in picks])
    elif weights is None:
        est, draws = v.mean(), v[picks].mean(1)
    else:
        w = np.asarray(weights, dtype=float)
        est, total = (w * v).sum() / w.sum(), w[picks].sum(1)
        draws = np.divide((w[picks] * v[picks]).sum(1), total, out=np.full(B, np.nan), where=total != 0)
    return (float(est), *percentile_interval(draws), draws)


def boot(values, B: int, seed):
    return percentile_boot(values, B, seed)[:3]


# ---- statistics on unit values ----

def _mean_of(d, e, cell, B, seed, n_r, n_miss):
    per = to_resampled(d, e)
    est, lo, hi = boot(per.to_numpy(float), B, seed)
    return est, lo, hi, len(per), n_r, n_miss, _records(e, cell, per)


@statistic
def difference(rows, scores, e, cell, B, seed):
    """Mean over resampled units of arm - against (paired on sampling units), or of the arm alone."""
    d, n_r, n_miss = paired_units(rows, scores, e, e.arm, e.against, e.value, cell)
    return _mean_of(d, e, cell, B, seed, n_r, n_miss)


STATISTICS["mean"] = difference


@statistic
def quantile(rows, scores, e, cell, B, seed):
    """Empirical quantile of resampled-unit values, retaining one-sided censored values in the ranks."""
    if e.against is not None:
        raise ValueError("quantile takes one arm without a reference")
    per, n_r, n_miss = _per_unit(rows, scores, e, e.arm, cell)
    x = per.to_numpy(float)
    if not len(x):
        return None, None, None, 0, n_r, n_miss, []
    q = float(e.params.get("q", 0.5))
    if q in (0, 1):
        extreme = per.min() if q == 0 else per.max()
        return float(extreme), None, None, len(x), n_r, n_miss, _quantile_records(e, cell, per)
    picks = _resample(np.random.default_rng(seed), len(x), B)
    reps = np.quantile(x[picks], q, axis=1, method="inverted_cdf")
    point = np.quantile(x, q, method="inverted_cdf")
    lo, hi = np.quantile(reps, [0.025, 0.975], method="inverted_cdf")
    return (*(float(v) if np.isfinite(v) else None for v in (point, lo, hi)),
            len(x), n_r, n_miss, _quantile_records(e, cell, per))


def _quantile_records(e, cell, per):
    records = _records(e, cell, per)
    for row in records:
        if np.isinf(row["value"]):
            row["value"] = str(row["value"])
    return records


@statistic
def mean_minus_paired_difference(rows, scores, e, cell, B, seed):
    """Marginal learned mean minus the matched lift, a control tick on unequal arm support."""
    marginal, _, _ = paired_units(rows, scores, e, e.arm, None, e.value, cell)
    delta, n, missing = paired_units(rows, scores, e, e.arm, e.against, e.value, cell)
    ma, md = to_resampled(marginal, e), to_resampled(delta, e)
    point = float(ma.mean() - md.mean()) if len(ma) and len(md) else None
    return (point, None, None, len(ma), n, missing,
            _records(e, cell, ma, group="learned") + _records(e, cell, md, group="lift"))


@statistic
def did(rows, scores, e, cell, B, seed):
    """(arm1 - against1) - (arm2 - against2) on common sampling units; columns in params["across"] are left out of the
    second pairing (the same unit under two forms: a lift on one template minus its lift on another)."""
    arms = e.arm if isinstance(e.arm, list) else [e.arm, e.arm]
    refs = e.against if isinstance(e.against, list) else [e.against, e.against]
    vals = e.value if isinstance(e.value, list) else [e.value, e.value]
    parts = [paired_units(rows, scores, e, a, b, v, cell) for a, b, v in zip(arms, refs, vals)]
    across = [c for c in e.params.get("across", ()) if c in parts[0][0].columns]
    d = paired(*(p[0].drop(columns=across) for p in parts), e)
    return _mean_of(d, e, cell, B, seed, parts[0][1] + parts[1][1], parts[0][2] + parts[1][2])


@statistic
def unpaired(rows, scores, e, cell, B, seed):
    """Arm minus `against` as two groups of sampling units: the difference of their means within each resampled unit
    (units with both groups)."""
    a, b = cell_rows(rows, e.arm, cell), cell_rows(rows, e.against, cell, of=e.arm)
    va, vb = compute(a, scores, e.value), compute(b, scores, e.value)
    ma, mb = to_resampled(unit_values(a, va, e), e), to_resampled(unit_values(b, vb, e), e)
    per = (ma - mb).dropna()
    est, lo, hi = boot(per.to_numpy(float), B, seed)
    return est, lo, hi, len(per), len(a) + len(b), int(va.isna().sum() + vb.isna().sum()), _records(e, cell, per)


@statistic
def count(rows, scores, e, cell, B, seed):
    d, n_r, n_miss = paired_units(rows, scores, e, e.arm, e.against, e.value, cell)
    per = to_resampled(d, e)
    return (float(per.sum()) if len(per) else None), None, None, len(per), n_r, n_miss, _records(e, cell, per)


@statistic
def unit_difference(rows, scores, e, cell, B, seed):
    """Mean over common resampled units of the arm's unit mean minus the against's (each may be [pos, neg])."""
    pa, na, ma = _per_unit(rows, scores, e, e.arm, cell)
    pb, nb, mb = _per_unit(rows, scores, e, e.against, cell)
    common = pa.index.intersection(pb.index)
    diff = pa.loc[common] - pb.loc[common]
    est, lo, hi = boot(diff.to_numpy(float), B, seed)
    return est, lo, hi, len(diff), na + nb, ma + mb, _records(e, cell, diff)


def _two_group_draws(rows, scores, e, cell, B, seed):
    """(point, draws, n_units, n_rows, n_missing, unit records) of the difference of resampled-unit means of the groups
    `arm` and `against`; units in both groups are drawn jointly, disjoint groups independently."""
    ua, na, ma = _per_unit(rows, scores, e, e.arm, cell)
    ub, nb, mb = _per_unit(rows, scores, e, e.against, cell, of=e.arm)
    n_r, n_miss = na + nb, ma + mb
    all_u = sorted(set(ua.index) | set(ub.index))
    recs = _records(e, cell, ua, group="a") + _records(e, cell, ub, group="b")
    if not len(ua) or not len(ub):
        return None, np.array([]), len(all_u), n_r, n_miss, recs
    rng = np.random.default_rng(seed)
    if set(ua.index) & set(ub.index):
        x, y = ua.reindex(all_u).to_numpy(float), ub.reindex(all_u).to_numpy(float)
        idx = _resample(rng, len(all_u), B)
        xb, yb = x[idx], y[idx]
        nx, ny = np.isfinite(xb).sum(1), np.isfinite(yb).sum(1)
        reps = (np.divide(np.nansum(xb, 1), nx, out=np.full(B, np.nan), where=nx > 0)
                - np.divide(np.nansum(yb, 1), ny, out=np.full(B, np.nan), where=ny > 0))
    else:
        xa, xb_ = ua.to_numpy(float), ub.to_numpy(float)
        reps = (xa[_resample(rng, len(xa), B)].mean(1)
                - xb_[_resample(rng, len(xb_), B)].mean(1))
    return float(ua.mean() - ub.mean()), reps, len(all_u), n_r, n_miss, recs


@statistic
def two_group_difference(rows, scores, e, cell, B, seed):
    point, reps, n_u, n_r, n_miss, recs = _two_group_draws(rows, scores, e, cell, B, seed)
    lo, hi = percentile_interval(reps) if point is not None else (None, None)
    return point, lo, hi, n_u, n_r, n_miss, recs


@statistic
def detectable(rows, scores, e, cell, B, seed):
    """Minimum detectable effect at 80% power, two-sided 95% (one-sample from unit SD, or two-group from bootstrap SE)."""
    if e.against is not None and not e.params.get("paired", False):
        _, reps, n_u, n_r, n_miss, _ = _two_group_draws(rows, scores, e, cell, B, seed)
        valid = reps[np.isfinite(reps)]
        return (float(Z_80_95 * np.std(valid, ddof=1)) if valid.size > 1 else None), None, None, n_u, n_r, n_miss, []
    d, n_r, n_miss = paired_units(rows, scores, e, e.arm, e.against, e.value, cell)
    per = to_resampled(d, e).to_numpy(float)
    est = float(Z_80_95 * np.std(per, ddof=1) / np.sqrt(len(per))) if len(per) > 1 else None
    return est, None, None, len(per), n_r, n_miss, []


# ---- ratios of sums ----

def _ratio_parts(rows, scores, e, cell):
    """Resampled-unit [n0, d0(, n1, d1)] of the unit-mean ratios, rows read, rows without a value."""
    if isinstance(e.arm, list):   # [num, den(, num', den')] arms, each minus its `against`
        refs = e.against if isinstance(e.against, list) else [e.against] * len(e.arm)
        parts = [paired_units(rows, scores, e, a, b, e.value, cell) for a, b in zip(e.arm, refs)]
        names = ("n0", "d0", "n1", "d1")[:len(parts)]
        if (e.denominator or {}).get("paired", True):   # on the sampling units of every part
            keys = [k for k in parts[0][0].columns if k != "value"]
            d = parts[0][0].rename(columns={"value": "n0"})
            for (p, _, _), n in zip(parts[1:], names[1:]):
                d = d.merge(p.rename(columns={"value": n}), on=keys)
            per = pd.concat([to_resampled(d[keys + [n]].rename(columns={n: "value"}), e).rename(n) for n in names], axis=1)
        else:
            per = pd.concat([to_resampled(p[0], e).rename(n) for p, n in zip(parts, names)], axis=1, join="inner")
        return per, sum(p[1] for p in parts), sum(p[2] for p in parts)
    num, n1, m1 = paired_units(rows, scores, e, e.arm, e.against, e.value, cell)
    d = {"arm": e.arm, "against": e.against, "value": e.value, **(e.denominator or {})}
    if e.params.get("per_unit") == "available":
        ref = cell_rows(rows, d["arm"], cell, of=e.arm)
        den, n2, m2 = paired_units(ref, scores, e, d["arm"], d["against"], d["value"], {})
        parts = pd.concat([to_resampled(num, e).rename("n0"), to_resampled(den, e).rename("n1")], axis=1)
        return parts.fillna(0).assign(d0=parts["n0"].notna().astype(float),
                                      d1=parts["n1"].notna().astype(float)), n1 + n2, m1 + m2
    r = _in_cell(rows, {k: x for k, x in cell.items() if k != "arm"})
    if d.get("paired", True):     # the denominator on the sampling units of the numerator's arm rows
        keys = ["model", "form", "unit"]
        own = cell_rows(rows, e.arm, cell).reindex(columns=keys).fillna("").drop_duplicates()
        r = r[r.reindex(columns=keys).fillna("").merge(own, how="left", indicator=True)["_merge"].eq("both").to_numpy()]
    den, n2, m2 = paired_units(r, scores, e, d["arm"], d["against"], d["value"], {})
    if e.params.get("per_unit") in ("sum", "ratio"):
        both = num.merge(den, on=[k for k in num.columns if k != "value"], suffixes=("", "_d"))
        per = both.groupby(e.unit, sort=True)[["value", "value_d"]].sum().set_axis(["n0", "d0"], axis=1)
    else:
        per = pd.concat([to_resampled(num, e).rename("n0"), to_resampled(den, e).rename("d0")], axis=1, join="inner")
    return per, n1 + n2, m1 + m2


def _row_sums(rows, scores, e, cell, domain):
    """(rows in `domain`, per resampled unit [n, d] the value sum and count of the cell's rows there; normalize: both
    over the unit's rows in the cell; include_all_units: retain zero counts outside the domain; macro: the unit's mean over 1, units without a value at 0)."""
    c = cell_rows(rows, e.arm, cell)
    a = c
    for k, x in domain.items():
        a = a[a[k] == x]
    a = a.assign(value=compute(a, scores, e.value)).dropna(subset=["value"])
    if e.against is not None:
        b = cell_rows(rows, e.against, cell, of=e.arm)
        b = b.assign(reference=compute(b, scores, e.value)).dropna(subset=["reference"])
        keys = ["model", "form", "unit"]
        a = a.merge(b[keys + ["reference"]], on=keys, validate="one_to_one")
        a["value"] -= a["reference"]
    sums = a.groupby(e.unit)["value"].agg(n="sum", d="size")
    if e.params.get("macro"):
        sums = sums.div(sums["d"], axis=0).reindex(c[e.unit].unique(), fill_value=0).sort_index()
    if e.params.get("normalize") or e.params.get("include_all_units"):
        exposure = c.groupby(e.unit).size()
        sums = sums.reindex(exposure.index, fill_value=0)
        if e.params.get("normalize"):
            sums = sums.div(exposure, axis=0)
    return a, sums


@statistic
def ratio(rows, scores, e, cell, B, seed):
    """sum(n0) / sum(d0) over resampled units (minus sum(n1) / sum(d1) for a second pair), percentile bootstrap within
    params["strata"], draws with a zero denominator dropped. params["per_unit"]: mean (unit means of arm - against over
    those of `denominator`, or of a list of arms [num, den(, num', den')]), sum, ratio (the mean of the units' own
    ratios), available (ratio of two means over their own available units), or rows (value sums over row counts;
    `domain`, `normalize`, `macro`, `reference_domain`)."""
    p, how = e.params, e.params.get("per_unit")
    if how == "rows":
        a, per = _row_sums(rows, scores, e, cell, p.get("domain", {}))
        n_u, n_r, n_miss = int(a[e.unit].nunique()), len(a), 0
        if "reference_domain" in p:
            ref = _row_sums(rows, scores, e, cell, p["reference_domain"])[1].reindex(per.index, fill_value=0)
            per = per.assign(n1=ref["n"], d1=ref["d"])
        per = per.rename(columns={"n": "n0", "d": "d0"})
    else:
        per, n_r, n_miss = _ratio_parts(rows, scores, e, cell)
        n_u = len(per)
    strata = None
    if "strata" in p and len(per):
        s = cell_rows(rows, e.arm, cell).groupby(e.unit)[p["strata"]].first()
        strata = s.reindex(per.index).to_numpy()
    recs = [{"estimand": e.name, "by": cell, "unit": str(r.Index), "num": float(r.n0), "den": float(r.d0),
             **({"ref_num": float(r.n1), "ref_den": float(r.d1)} if how == "available" else {}),
             **({"stratum": strata[i]} if strata is not None else {})} for i, r in enumerate(per.itertuples())]
    if not n_u or per.empty:
        return None, None, None, n_u, n_r, n_miss, recs
    if how == "ratio":
        per = per[per["d0"] != 0]
        est, lo, hi = boot((per["n0"] / per["d0"]).to_numpy(float), B, seed)
        return est, lo, hi, len(per), n_r, n_miss, recs
    rng, n = np.random.default_rng(seed), len(per)
    groups = [None] if strata is None else sorted(set(strata.tolist()), key=str)
    indices = (np.arange(n) if g is None else np.flatnonzero(strata == g) for g in groups)
    W = _multinomial_weights(np.zeros((B, n)), indices, rng)
    S = {c: np.r_[x.sum(), W @ x] for c in per for x in [per[c].to_numpy(float)]}
    ok = (S["d0"] != 0) & ((S["d1"] != 0) if "d1" in S else True)
    if floor := p.get("min_abs_mean_denominator"):
        ok &= np.abs(S["d0"]) >= n * float(floor)
    with np.errstate(divide="ignore", invalid="ignore"):
        stat = S["n0"] / S["d0"]
        if "d1" in S:
            ref = S["n1"] / S["d1"]
            stat = stat / ref if how == "available" else stat - ref
            if how == "available":
                ok &= ref != 0
    if not ok[0]:
        return None, None, None, n_u, n_r, n_miss, recs
    lo, hi = percentile_interval(np.where(ok[1:], stat[1:], np.nan))
    return float(stat[0]), lo, hi, n_u, n_r, n_miss, recs


# ---- fits and ranks ----

def _slope_terms(r, scores, e, within):
    """Per-unit sufficient statistics [n, sx, sy, sxx, sxy] of OLS of value on covariate."""
    if not len(r):
        return {}, 0, 0
    y, x = compute(r, scores, e.value), compute(r, scores, e.covariate)
    d = pd.DataFrame({"u": r[e.unit], "x": x, "y": y})
    n_miss = int(d[["x", "y"]].isna().any(axis=1).sum())
    d = d.dropna()
    terms = {}
    for u, g in d.groupby("u", sort=True):
        xv, yv = g["x"].to_numpy(float), g["y"].to_numpy(float)
        if within:
            if np.ptp(xv) == 0:
                continue
            xv, yv = xv - xv.mean(), yv - yv.mean()
        terms[u] = np.array([len(xv), xv.sum(), yv.sum(), xv @ xv, xv @ yv], float)
    return terms, len(d), n_miss


def _solve_slope(T, within):
    n, sx, sy, sxx, sxy = np.moveaxis(T, -1, 0)
    den = sxx if within else sxx - np.divide(sx * sx, n, out=np.zeros_like(n), where=n > 0)
    num = sxy if within else sxy - np.divide(sx * sy, n, out=np.zeros_like(n), where=n > 0)
    return np.divide(num, den, out=np.full(np.shape(den), np.nan), where=den > 1e-10)


@statistic
def slope(rows, scores, e, cell, B, seed):
    """Pooled or within-unit OLS slope of value on covariate (or difference of slopes vs `against`), unit bootstrap."""
    within = bool(e.params.get("within", False))
    a = cell_rows(rows, e.arm, cell)
    ta, n_r, n_miss = _slope_terms(a, scores, e, within)
    if e.against is None:
        if not ta:
            return None, None, None, 0, n_r, n_miss, []
        T = np.stack([ta[u] for u in sorted(ta)])
        point = float(_solve_slope(T.sum(0), within))
        if not np.isfinite(point):
            return None, None, None, len(T), n_r, n_miss, []
        lo, hi = percentile_interval(_solve_slope(T[_resample(np.random.default_rng(seed), len(T), B)].sum(1), within))
        return point, lo, hi, len(T), n_r, n_miss, []
    b = cell_rows(rows, e.against, cell, of=e.arm)
    if e.params.get("match_covariate") and len(a) and len(b):
        xb, xa = compute(b, scores, e.covariate), compute(a, scores, e.covariate)
        by_x = defaultdict(set)
        for u, x in zip(b[e.unit].astype(str), xb):
            if np.isfinite(x):
                by_x[x].add(u)
        a = a[[np.isfinite(x) and any(ub != ua for ub in by_x.get(x, ())) for ua, x in zip(a[e.unit].astype(str), xa)]]
        b = b[xb.isin(set(compute(a, scores, e.covariate).dropna().tolist()))]
        ta, n_r, n_miss = _slope_terms(a, scores, e, within)
    tb, nb, mb = _slope_terms(b, scores, e, within)
    units_all = sorted(set(ta) | set(tb))
    if not ta or not tb:
        return None, None, None, len(units_all), n_r + nb, n_miss + mb, []
    zero = np.zeros(5)
    Ta = np.stack([ta.get(u, zero) for u in units_all])
    Tb = np.stack([tb.get(u, zero) for u in units_all])
    pa, pb = float(_solve_slope(Ta.sum(0), within)), float(_solve_slope(Tb.sum(0), within))
    if not (np.isfinite(pa) and np.isfinite(pb)):
        return None, None, None, len(units_all), n_r + nb, n_miss + mb, []
    idx = _resample(np.random.default_rng(seed), len(units_all), B)
    lo, hi = percentile_interval(_solve_slope(Ta[idx].sum(1), within) - _solve_slope(Tb[idx].sum(1), within))
    return float(pa - pb), lo, hi, len(units_all), n_r + nb, n_miss + mb, []


def _cluster_fit(rows, scores, e, cell, B, seed, terms, combine):
    """A statistic of per-unit sufficient statistics `terms(group)` summed over units; cluster bootstrap over `unit`."""
    a = cell_rows(rows, e.arm, cell)
    if not len(a):
        return None, None, None, 0, 0, 0, []
    d = pd.DataFrame({"u": a[e.unit], "y": compute(a, scores, e.value),
                      **({"x": compute(a, scores, e.covariate)} if e.covariate is not None else {})})
    n_miss = int(d.drop(columns="u").isna().any(axis=1).sum())
    d = d.dropna()
    if not len(d):
        return None, None, None, 0, 0, n_miss, []
    T = np.stack([terms(g) for _, g in d.groupby("u", sort=True)]).astype(float)
    point = float(combine(T.sum(0)))
    if not np.isfinite(point):
        return None, None, None, len(T), len(d), n_miss, []
    lo, hi = percentile_interval(combine(T[_resample(np.random.default_rng(seed), len(T), B)].sum(1)))
    return point, lo, hi, len(T), len(d), n_miss, []


@statistic
def r2(rows, scores, e, cell, B, seed):
    """R^2 of covariate (prediction) against value (target), cluster bootstrap over `unit`."""
    def combine(M):
        n, sy, sy2, sse = np.moveaxis(M, -1, 0)
        sst = sy2 - np.divide(sy * sy, n, out=np.zeros_like(n), where=n > 0)
        return np.where(sst > 0, 1.0 - np.divide(sse, sst, out=np.full_like(sse, np.nan), where=sst > 0), np.nan)
    return _cluster_fit(rows, scores, e, cell, B, seed,
                        lambda g: [len(g), g["y"].sum(), (g["y"] ** 2).sum(), ((g["y"] - g["x"]) ** 2).sum()], combine)


@statistic
def sd(rows, scores, e, cell, B, seed):
    """Row-level standard deviation (`ddof` in params, default 1), cluster bootstrap over `unit`."""
    ddof = int(e.params.get("ddof", 1))

    def combine(M):
        n, s1, s2 = np.moveaxis(M, -1, 0)
        num = np.maximum(s2 - np.divide(s1 * s1, n, out=np.zeros_like(n), where=n > 0), 0.0)
        return np.sqrt(np.divide(num, n - ddof, out=np.full_like(num, np.nan), where=n - ddof > 0))
    a = cell_rows(rows, e.arm, cell)
    if 0 < compute(a, scores, e.value).notna().sum() <= ddof:
        return None, None, None, a[e.unit].nunique(), 0, 0, []
    return _cluster_fit(rows, scores, e, cell, B, seed, lambda g: [len(g), g["y"].sum(), (g["y"] ** 2).sum()], combine)


@statistic
def normal_mde(rows, scores, e, cell, B, seed):
    """Minimum detectable mean at the observed unit SD, using a two-sided normal approximation."""
    from scipy.stats import norm

    d, n_rows, n_missing = paired_units(rows, scores, e, e.arm, e.against, e.value, cell)
    per = to_resampled(d, e)
    power, level = float(e.params.get("power", .8)), float(e.params.get("level", .95))
    z = norm.ppf((1 + level) / 2) + norm.ppf(power)
    mde = float(z * per.std(ddof=1) / np.sqrt(len(per))) if len(per) > 1 else None
    return mde, None, None, len(per), n_rows, n_missing, _records(e, cell, per)


@statistic
def weighted_auroc(rows, scores, e, cell, B, seed):
    """AUROC of the covariate for the binary outcome, each row weighted 1 / (rows of its resampled unit); two
    covariates: the paired difference of their AUROCs. Resampled units are clusters of rows."""
    r = cell_rows(rows, e.arm, cell)
    covs = e.covariate if isinstance(e.covariate, list) else [e.covariate]
    d = pd.DataFrame({"g": r[e.unit], "y": compute(r, scores, e.value),
                      **{f"x{i}": compute(r, scores, c) for i, c in enumerate(covs)}}).dropna()
    if d["y"].nunique() < 2:
        return None, None, None, 0, len(d), 0, []
    gi, keys = pd.factorize(d["g"], sort=True)
    w = 1.0 / d["g"].map(d["g"].value_counts()).to_numpy(float) if e.statistic == "weighted_auroc" else None
    d["x0"] *= e.params.get("direction", 1)
    y = d["y"].to_numpy(int)
    picks = _resample(np.random.default_rng(seed), len(keys), B)
    terms = [_unit_auroc_terms(d[f"x{i}"], y, gi, len(keys), w) for i in range(len(covs))]
    point = sum((1 if i == 0 else -1) * K.sum() / (P.sum() * N.sum()) for i, (K, P, N) in enumerate(terms))
    draws = sum((1 if i == 0 else -1) * _resampled_aurocs(*t, picks) for i, t in enumerate(terms))
    units = ([dict(estimand=e.name, by=cell, unit=str(k), scores=g["x0"].tolist(), labels=g["y"].tolist())
              for k, g in d.groupby("g", sort=True)] if e.statistic == "auroc" else [])
    lo, hi = percentile_interval(draws)
    return float(point), lo, hi, len(keys), len(d), 0, units


STATISTICS["auroc"] = weighted_auroc


# ---- estimate ----

def estimate_row(name, by, statistic, point, interval=None, *, n_units=None, n_rows=None, **fields) -> dict:
    """One estimates row; a non-finite point or bound is None."""
    finite = lambda x: float(x) if x is not None and np.isfinite(x) else None
    lo, hi = interval if interval is not None else (None, None)
    return dict(estimand=name, by=by, statistic=statistic, estimate=finite(point), lo=finite(lo), hi=finite(hi),
                level=0.95, n_units=n_units, n_rows=n_rows, **fields)


def estimate(rows: pd.DataFrame, scores: pd.DataFrame | None, estimands, *, B: int = 10_000, seed: int = 0,
             run: dict | None = None) -> tuple[list[dict], list[dict]]:
    """(estimates rows, estimate_units rows) of every estimand and cell of its `by` columns."""
    out, units = [], []
    for e in estimands:
        e = e if isinstance(e, Estimand) else Estimand.of(e)
        m = pd.Series(True, index=rows.index)
        for w in [e.where] if isinstance(e.where, (str, dict)) else e.where or ():
            if isinstance(w, str):
                m &= WHERE[w](rows)
            else:
                on = w["keys"]
                ref = pd.MultiIndex.from_frame(select(rows, w["matching"])[on].dropna())
                m &= pd.MultiIndex.from_frame(rows[on]).isin(ref)
        r = rows[m]
        if e.statistic in TABLE_STATISTICS:
            o, u = TABLE_STATISTICS[e.statistic](r, scores, e, B=B, seed=seed, run=run)
            out += o
            units += u
            continue
        cells = [{}]
        if e.by:
            arms = e.arm if isinstance(e.arm, list) else [e.arm]
            if e.statistic in {"did", "ratio", "unit_difference", "two_group_difference", "detectable"}:
                # The first component defines the cells of a paired contrast or ratio.
                arms = arms[:1]
            keys = {tuple(k) for a in arms for k in select(r, a)[list(e.by)].dropna().to_numpy().tolist()}
            cells = [dict(zip(e.by, k)) for k in sorted(keys, key=lambda k: [str(v) for v in k])]
        for cell in cells:
            sd_ = _seed(seed, e.seed_name or e.name, sorted(cell.items()), (run or {}).get("model"))
            est, lo, hi, n_u, n_r, n_miss, u = STATISTICS[e.statistic](r, scores, e, cell, B, sd_)
            units += u
            out.append(estimate_row(e.name, cell, e.statistic, est, (lo, hi), n_units=n_u, n_rows=n_r, **(run or {}),
                                    value=str(e.value), arm=None if e.arm is None else str(e.arm),
                                    against=None if e.against is None else str(e.against), n_missing=n_miss,
                                    unit=e.unit, B=B, seed=sd_))
    return out, units


# ---- estimators on saved unit records ----

def bootstrap_ci(values, *, B=B_DEFAULT, seed=SEED_DEFAULT) -> dict:
    """{"estimate", "ci", "n", "B", "seed", ...} of the mean of one value per unit ({unit: value}: in unit order)."""
    if isinstance(values, Mapping):
        values = [values[k] for k in sorted(values)]
    est, lo, hi, _ = percentile_boot(values, B, seed)
    return {"n": len(values), "level": 0.95, "B": B, "seed": seed, "method": "unit percentile bootstrap",
            "estimate": est, "ci": None if est is None else [lo, hi]}


def unit_bootstrap(values_by_unit: Mapping, rng: np.random.Generator, *, B: int = 2000, statistic=np.mean) -> dict:
    """statistic of one value per unit with a percentile 95% interval over units; fewer than 3 units: no interval."""
    v = [values_by_unit[u] for u in sorted(values_by_unit)]
    if len(v) < 3:
        return {"est": float(statistic(v)) if v else None, "lo": None, "hi": None, "n": len(v)}
    est, lo, hi, _ = percentile_boot(v, B, rng, stat=None if statistic is np.mean else statistic)
    return {"est": est, "lo": lo, "hi": hi, "n": len(v)}


def tie_round(x):
    """Scores rounded to 1e-9, so the tie set does not depend on ULP-level platform differences."""
    return np.round(np.asarray(x, dtype=float), 9)


def bootstrap_p(draws, null: float = 0.0) -> float:
    """Two-sided bootstrap p 2 min(P(t* <= null), P(t* >= null)) over the finite draws, in [1 / (draws + 1), 1]."""
    d = np.asarray(draws, dtype=float)
    d = d[np.isfinite(d)]
    if not d.size:
        return float("nan")
    return float(min(1.0, max(2 * min((d <= null).mean(), (d >= null).mean()), 1 / (d.size + 1))))


def rank_auroc(scores, labels) -> float | None:
    """P(positive scores above a negative), ties (after `tie_round`) half; None without both classes."""
    s, y = tie_round(scores), np.asarray(labels, int)
    s, y = s[(y == 1) | (y == 0)], y[(y == 1) | (y == 0)]
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    if not n_pos or not n_neg:
        return None
    return float((sps.rankdata(s)[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _unit_auroc_terms(scores, labels, units, n_units, weights=None):
    """K[u, v]: the pairwise AUROC terms of unit u's positives against unit v's negatives; P, N: each unit's positives
    and negatives (rows weighted by `weights`). A resample with unit counts w has AUROC w'Kw / ((w.P)(w.N))."""
    s, y, units = tie_round(scores), np.asarray(labels, int), np.asarray(units)
    w = np.ones(len(s)) if weights is None else np.asarray(weights, float)
    to = {}
    for c in (1, 0):
        m = y == c
        to[c] = np.zeros((n_units, int(m.sum())))
        to[c][units[m], np.arange(int(m.sum()))] = w[m]
    p, n = s[y == 1][:, None], s[y == 0][None, :]
    return to[1] @ ((p > n) + 0.5 * (p == n)) @ to[0].T, to[1].sum(1), to[0].sum(1)


def _resampled_aurocs(K, P, N, picks) -> np.ndarray:
    """Pooled AUROC of each resample (rows of unit indices); NaN without positives or negatives. Blocks bound memory."""
    n_units, out = len(P), np.empty(len(picks))
    for start in range(0, len(picks), 2000):
        block = picks[start:start + 2000]
        flat = (np.arange(len(block))[:, None] * n_units + block).ravel()
        w = np.bincount(flat, minlength=len(block) * n_units).reshape(len(block), n_units).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[start:start + 2000] = ((w @ K) * w).sum(1) / ((w @ P) * (w @ N))
    return out


def clustered_auroc_draws(scores, labels, subjects, population, rng, *, B):
    """(pooled AUROC, [B] AUROCs of resamples of the clusters in `population`, clusters without rows included)."""
    population = np.unique(population)
    K, P, N = _unit_auroc_terms(scores, labels, np.searchsorted(population, subjects), len(population))
    return rank_auroc(scores, labels), _resampled_aurocs(K, P, N, _resample(rng, len(population), B))


def cluster_auroc(rows: Iterable[dict], key: str, label: str, rng: np.random.Generator, *, draws: int = 400) -> dict:
    """Pooled AUROC of `key` for `label` over rows with a `subject`, subjects resampled with their rows; resamples
    without both classes are left out."""
    d = [(r["subject"], r[key], r[label]) for r in rows if r.get(key) is not None]
    units, scores, labels = (list(x) for x in zip(*d)) if d else ([], [], [])
    est, values = rank_auroc(scores, labels), np.empty(0)
    if units and draws:
        values = clustered_auroc_draws(scores, labels, units, units, rng, B=draws)[1]
        values = values[np.isfinite(values)]
    lo, hi = percentile_interval(values)
    return {"est": est, "lo": lo, "hi": hi, "n": len(set(units)), "rows": len(d)}


def comparison_distribution(units: Mapping, rng: np.random.Generator, *, B: int = B_DEFAULT) -> tuple:
    """(estimate, [B] bootstrap draws, units) of one comparison's per-unit inputs; ``estimator``: mean (``values``,
    ``weights``, ``strata``), ratio (num, den), ratio_diff (a1/b1 - a2/b2), auroc (by subject) or precomputed."""
    kind = units.get("estimator", "mean")
    if kind == "mean":
        est, _, _, draws = percentile_boot(units["values"], B, rng, weights=units.get("weights"),
                                           strata=units.get("strata"))
        return est, draws, len(units["values"])
    if kind == "precomputed":
        return units["estimate"], np.asarray(units["draws"], float), units["n"]
    if kind in ("ratio", "ratio_diff"):
        parts = [np.asarray(units[k], float) for k in (("num", "den") if kind == "ratio" else ("a1", "b1", "a2", "b2"))]
        idx = _resample(rng, parts[0].size, B)
        S = [np.r_[p.sum(), p[idx].sum(1)] for p in parts]
        stat = S[0] / S[1] - (S[2] / S[3] if kind == "ratio_diff" else 0)
        return stat[0], stat[1:], parts[0].size
    if kind == "auroc":
        est, draws = clustered_auroc_draws(units["scores"], units["labels"], units["subjects"], units["subjects"], rng, B=B)
        return est, draws, len(set(units["subjects"]))
    raise ValueError(f"unknown estimator {kind!r}")


SIGNFLIP_ESTIMATORS = ("mean", "ratio")


def _sign_vectors(n):
    return np.array(list(itertools.product([1, -1], repeat=n)))


def signflip_interval(units: Mapping, *, points=2000, level=.95):
    """Grid inversion of the exact paired mean or ratio test. No finite interval for fewer than six units."""
    kind = units.get("estimator", "mean")
    if kind == "ratio":
        num, den = (np.asarray(units[k], float) for k in ("num", "den"))
    elif kind == "mean":
        x = np.asarray(units["values"], float)
        den = np.ones_like(x) if units.get("weights") is None else np.asarray(units["weights"], float)
        num = den * x
    else:
        return None, None
    if not 6 <= len(num) <= 16 or not np.isfinite(num).all() or not (den > 0).all():
        return None, None
    x = num / den
    if x.min() == x.max():
        return float(x[0]), float(x[0])
    grid = np.linspace(x.min(), x.max(), points)
    signs = _sign_vectors(len(x))
    intercept = signs @ num
    slope = signs @ den
    center, weight = num.sum(), den.sum()
    accepted = [d for d in grid
                if (np.abs(intercept - slope * d) >= abs(center - weight * d) - 1e-12 * weight).mean() > 1 - level]
    return (float(accepted[0]), float(accepted[-1])) if accepted else (None, None)


def signflip_p(units: Mapping, rng: np.random.Generator, null: float = 0.0, *, B: int = B_DEFAULT) -> tuple[float, str]:
    """Sign-flip permutation p of a paired per-unit difference from `null` (the weighted mean of values - null, or the
    sum of num - null * den); exact up to 16 units, else B random sign vectors."""
    kind = units.get("estimator", "mean")
    if kind not in SIGNFLIP_ESTIMATORS:
        raise ValueError(f"a sign-flip p needs per-unit paired differences ({', '.join(SIGNFLIP_ESTIMATORS)} units); "
                         f"got {kind} units")
    if kind == "ratio":
        v, w = np.asarray(units["num"], float) - null * np.asarray(units["den"], float), None
    else:
        v = np.asarray(units["values"], float) - null
        w = None if units.get("weights") is None else np.asarray(units["weights"], float)
    w = np.ones_like(v) if w is None else w
    n = v.size
    observed = abs((w * v).sum() / w.sum())
    exact = n <= 16
    signs = (_sign_vectors(n) if exact
             else np.where(rng.random((B, n)) < .5, 1, -1))
    m = np.abs((signs * (w * v)).sum(1) / w.sum())
    if exact:
        return float((m >= observed - 1e-12).mean()), "exact"
    return float(((m >= observed - 1e-12).sum() + 1) / (B + 1)), f"monte carlo {B:,}"


def within_subject_slope(rows, covariates: Callable[[dict], Sequence[float]], *, outcome: str = "unresolved", B=B_DEFAULT,
                         seed=SEED_DEFAULT) -> dict:
    """First covariate's coefficient of a linear probability model of `row[outcome]` with subject fixed effects,
    subject-cluster bootstrap; a rank-deficient design raises at the point and skips (and counts) a draw."""
    rows = list(rows)
    d = pd.DataFrame([[r["subject_id"], float(r[outcome]), *covariates(r)] for r in rows])
    d = d[d.groupby(0)[0].transform("size") >= 2] if len(d) else d
    if not len(d):
        return {"estimate": None, "ci": None, "n_subjects": 0, "n_rows": 0}
    code, subjects = pd.factorize(d[0], sort=True)
    Z = (d.iloc[:, 1:] - d.groupby(0).transform("mean")).to_numpy(float)   # [demeaned outcome, demeaned covariates]
    y, X = Z[:, 0], Z[:, 1:]
    n = len(subjects)
    gram, cross = np.zeros((n, X.shape[1], X.shape[1])), np.zeros((n, X.shape[1]))
    np.add.at(gram, code, X[:, :, None] * X[:, None, :])
    np.add.at(cross, code, X * y[:, None])

    def solve(w):
        xtx = np.tensordot(w, gram, axes=1)
        if np.linalg.matrix_rank(xtx) < xtx.shape[0]:
            raise np.linalg.LinAlgError("rank-deficient within-subject design")
        return float(np.linalg.solve(xtx, w @ cross)[0])

    point = solve(np.ones(n))
    boots = []
    for draw in _resample(np.random.default_rng(seed), n, B):
        try:
            boots.append(solve(np.bincount(draw, minlength=n).astype(float)))
        except np.linalg.LinAlgError:
            continue
    return {"estimate": point, "ci": list(map(float, np.quantile(boots, [.025, .975]))) if boots else None,
            "n_subjects": n, "n_rows": len(d), "n_bootstrap_used": len(boots), "B": B, "seed": seed}


def rank_correlation(a, b) -> float:
    """Spearman correlation; 0 when either side is constant."""
    if not np.ptp(a) or not np.ptp(b):
        return 0.0
    return float(sps.spearmanr(a, b).statistic)


def wilson_interval(k: int, n: int) -> list[float] | None:
    """Wilson score 95% interval of k successes in n trials; None without trials."""
    return list(map(float, proportion_confint(k, n, method="wilson"))) if n else None
