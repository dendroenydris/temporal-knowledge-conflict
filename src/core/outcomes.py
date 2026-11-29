"""Outcome functions: rows (and scores) -> one value per row, NaN where the row has no value. Estimands name them
with parameters ({"hit": "gold"}, {"margin": ["gold", "wp"]}); a study registers its own with `outcome`."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

OUTCOMES: dict[str, Callable] = {}


def outcome(fn: Callable) -> Callable:
    OUTCOMES[fn.__name__] = fn
    return fn


def labelled(rows: pd.DataFrame, role: str) -> pd.Series:
    """The identity that candidate role names in each row's unit (None when the unit has no such role)."""
    return rows["labels"].map(lambda d: (d or {}).get(role))


@outcome
def hit(rows, scores, role) -> pd.Series:
    """1 if the answer names the candidate of `role` (a single identity), 0 if it names something else or nothing."""
    target = labelled(rows, role)
    v = (rows["identity"] == target).astype(float)
    return v.where(rows["missing"].isna() & target.notna(), np.nan)


@outcome
def other(rows, scores, *roles) -> pd.Series:
    """1 if the answer names none of the candidates of `roles` (another holder, or nothing resolved)."""
    v = 1.0 - sum(hit(rows, scores, r).fillna(0.0) for r in roles)
    return v.where(rows["missing"].isna(), np.nan)


@outcome
def hit_any(rows, scores, *roles) -> pd.Series:
    """1 if the answer names the candidate of any of `roles` (distinct identities)."""
    v = sum(hit(rows, scores, r).fillna(0.0) for r in roles)
    return v.where(rows["missing"].isna(), np.nan)


@outcome
def names(rows, scores, role) -> pd.Series:
    """1 if the answer names the candidate of `role` among the identities it names (one or several)."""
    target = labelled(rows, role)
    v = pd.Series([float(t in (ids or ())) for t, ids in zip(target, rows["identities"])], index=rows.index)
    return v.where(rows["missing"].isna() & target.notna(), np.nan)


@outcome
def column(rows, scores, name) -> pd.Series:
    return pd.to_numeric(rows[name], errors="coerce").astype(float)


def candidate_scores(rows, scores, role, kind="full") -> pd.Series:
    """Score of the candidate of `role` in each row (NaN if not scored)."""
    s = scores[scores["kind"] == kind]
    by = dict(zip(zip(s["row"], s["candidate"]), s["value"]))
    target = labelled(rows, role)
    return pd.Series([by.get((r, t), np.nan) for r, t in zip(rows["row"], target)], index=rows.index, dtype=float)


@outcome
def margin(rows, scores, a, b, kind="full") -> pd.Series:
    """Score of role a minus score of role b."""
    return candidate_scores(rows, scores, a, kind) - candidate_scores(rows, scores, b, kind)


@outcome
def first_divergent_margin(rows, scores, a, b) -> pd.Series:
    """log P(a's token) - log P(b's token) at the first token where the two candidates differ."""
    s = scores[scores["kind"] == "first_divergent"]
    by = dict(zip(zip(s["row"], s["candidate"], s["versus"]), s["value"]))
    ta, tb = labelled(rows, a), labelled(rows, b)
    v = [by.get((r, x, y), np.nan) - by.get((r, y, x), np.nan) for r, x, y in zip(rows["row"], ta, tb)]
    return pd.Series(v, index=rows.index, dtype=float)


@outcome
def score(rows, scores, role, kind="full") -> pd.Series:
    return candidate_scores(rows, scores, role, kind)


@outcome
def choice_hit(rows, scores, role, tie=0.0, kind="full") -> pd.Series:
    """1 if the candidate of `role` has the highest score among the row's scored candidates, `tie` if it shares the
    highest score, 0 otherwise (NaN if the row is missing or the candidate is not scored)."""
    s = scores[scores["kind"] == kind]
    top = s.groupby("row")["value"].max()
    n_top = s[s["value"] == s["row"].map(top)].groupby("row").size()
    own = candidate_scores(rows, scores, role, kind)
    best, ties = rows["row"].map(top), rows["row"].map(n_top)
    v = np.where(own == best, np.where(ties > 1, float(tie), 1.0), 0.0)
    ok = own.notna() & (rows["missing"].isna() if "missing" in rows.columns else True)
    return pd.Series(v, index=rows.index, dtype=float).where(ok, np.nan)


@outcome
def is_invalid(rows, scores) -> pd.Series:
    """1 if the answer resolved to no identity, 0 if it did (NaN if the row is missing)."""
    v = rows["identity"].isna().astype(float)
    return v.where(rows["missing"].isna(), np.nan) if "missing" in rows.columns else v


@outcome
def decoded(rows, scores, candidate="year", kind="decode", layer=None) -> pd.Series:
    """Decoded quantity from scores (kind='decode', candidate=<name>, optional layer); NaN where missing."""
    if scores is None or not len(scores):
        return pd.Series(np.nan, index=rows.index, dtype=float)
    s = scores[(scores["kind"] == kind) & (scores["candidate"] == candidate)]
    if layer is not None:
        s = s[s["layer"] == layer]
    by = dict(zip(s["row"], s["value"]))
    v = pd.Series([by.get(r, np.nan) for r in rows["row"]], index=rows.index, dtype=float)
    return v.where(rows["missing"].isna(), np.nan) if "missing" in rows.columns else v


def value_of(spec) -> tuple[str, tuple, dict]:
    """(name, args, kwargs) of an outcome spec: "hit:gold", {"hit": "gold"}, {"margin": ["gold", "wp"]},
    {"margin": {"a": "gold", "b": "wp", "kind": "first_divergent"}}."""
    if isinstance(spec, str):
        name, _, arg = spec.partition(":")
        return name, ((arg,) if arg else ()), {}
    (name, p), = dict(spec).items()
    if isinstance(p, dict):
        return name, (), dict(p)
    return name, tuple(p) if isinstance(p, (list, tuple)) else (p,), {}


def compute(rows: pd.DataFrame, scores: pd.DataFrame | None, spec) -> pd.Series:
    name, args, kw = value_of(spec)
    return OUTCOMES[name](rows, scores, *args, **kw)


@outcome
def equals(rows, scores, column, value):
    """1 where the row's `column` equals `value` (an answer class, for example), else 0."""
    return (rows[column].isin(value) if isinstance(value, (list, tuple)) else rows[column].eq(value)).astype(float)
