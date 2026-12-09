"""Compare a calendar shift to an inward shift at the two edges of a tenure."""
from collections import defaultdict

import numpy as np
import pandas as pd

from src.core import table
from src.core.stats import estimate_row
from src.reanalysis.tables import analyse, sampled, subject_draws, subject_weights
from src.studies.time_helpers import WINDOW_COLUMNS, boundary, reference_geometry, tenure, window_host_maps

GROUPS = ("wrong_period_known", "matched_correct")
SIDES = ("incoming", "outgoing")


def cut_interval(points, geo, asked, start, end, reference):
    fit = boundary(points, geo, asked, lo_y=start, hi_y=end, brackets=True)
    if "insufficient" in fit:
        return None
    edge, sign = geo["e"], geo["sg"]
    lo, hi = sorted(edge + sign * t for t in fit["brackets"])
    midpoint = None if fit["left_open"] or fit["right_open"] else edge + sign * np.mean(fit["hull"]) - reference
    return (lo - reference, hi - reference), midpoint


def reference_cuts(host):
    G, gold, year, points = (host[k] for k in ("G", "gold", "year", "map"))
    refs = [(year, host["T_w"])] if host["kind"] == GROUPS[0] else host["refs"]
    for ref, tw in refs:
        geo = reference_geometry(G, dict(gold=gold, year=ref, T_w=tw))
        if not geo or geo["e_plus"] is None:
            continue
        center = (geo["e"] + geo["e_plus"]) / 2
        if fit := cut_interval(points, geo, year, geo["m_g"], tw, center):
            same_spell = tenure(G, gold, year) == tuple(geo["tenure"])
            yield (*fit, -geo["sg"], tuple(geo["tenure"]) if same_spell else None)


def paired_cut(host):
    G, gold, year, points = (host[k] for k in ("G", "gold", "year", "map"))
    span = tenure(G, gold, year)
    if not span:
        return None, None
    edges = []
    for edge, sign in zip(span, (-1, 1)):
        other = next((y for y in range(edge + sign, (min(G) if sign < 0 else max(G)) + sign, sign)
                      if G.get(y)), None)
        if other is None or G[other] == gold or any(
                y not in G for y in range(min(edge, other), max(edge, other) + 1)):
            return None, None
        edges.append(dict(e=edge, sg=sign, g=abs(edge - other) - 1, gold=gold, e_plus=other))
    if not all(g and g["e_plus"] in points and g["e"] in points for g in edges):
        return None, None
    neighbors = [G[g["e_plus"]] for g in edges]
    left, right = (tenure(G, q, g["e_plus"])[i] for i, (q, g) in enumerate(zip(neighbors, edges)))
    local = [y for y, q in points.items() if q == gold and left < y < right]
    if not local:
        return span, None
    anchor = min(local, key=lambda y: (abs(2 * y - sum(span)), y))
    fits = [cut_interval({y: q for y, q in points.items() if q in (gold, neighbor)}, g, year,
                         anchor, outer, (g["e"] + g["e_plus"]) / 2)
            for neighbor, g, outer in zip(neighbors, edges, (left, right))]
    if any(f is None or f[1] is None for f in fits):
        return span, None
    (_, incoming), (_, outgoing) = fits
    return span, outgoing - incoming


def interval_shift(weights, lo, hi, *, inward=False):
    """Minimize subject-weighted absolute distance to the cut intervals."""
    ends = np.r_[lo, hi]
    order = np.argsort(ends)
    order = order[np.isfinite(ends[order])]
    if not len(order):
        return np.zeros(len(weights)), np.zeros(len(weights))
    ends = ends[order]
    acc = np.cumsum(weights[:, order % len(lo)], axis=1)
    target = weights @ np.isfinite(lo)
    tol = 1e-8
    a = np.where((target > tol) & (acc[:, -1] >= target - tol),
                 ends[np.argmax(acc >= target[:, None] - tol, axis=1)], -np.inf)
    b = np.where(acc[:, -1] > target + tol, ends[np.argmax(acc > target[:, None] + tol, axis=1)], np.inf)
    if inward:
        a, b = np.maximum(0, a), np.maximum(0, b)
    finite = np.isfinite(a) & np.isfinite(b)
    shift = np.where(finite, (np.where(finite, a, 0) + np.where(finite, b, 0)) / 2, np.clip(0, a, b))
    loss = np.sum(weights * np.maximum(0, np.maximum(lo - shift[:, None], shift[:, None] - hi)), axis=1)
    return shift, loss / weights.sum(axis=1)


def shift_draws(rows, B, seed, *, interval):
    labels, index, weights = subject_weights([r[0] for r in rows], B, seed)
    weights = weights[:, index] / np.bincount(index)[index]
    lo, hi = np.array([r[1] if interval else (r[2], r[2]) for r in rows]).T
    incoming = np.array([r[3] > 0 for r in rows])
    il, ih = np.where(incoming, lo, -hi), np.where(incoming, hi, -lo)
    values = []
    for i in range(0, len(weights), 512):
        w = weights[i:i+512]
        c, shared = interval_shift(w, lo, hi)
        a, inward = interval_shift(w, il, ih, inward=True)
        values.append([c, a, shared, inward, shared - inward])
    return len(labels), np.hstack(values)


@analyse
def analyse(cfg, result):
    e = cfg.study
    hosts = window_host_maps(table.read(e.inputs.rows, "rows", extra=WINDOW_COLUMNS))
    if e.inputs.additional:
        hosts.update(window_host_maps(table.read(e.inputs.additional, "rows", extra=WINDOW_COLUMNS)))
    by = dict(model=cfg.model.name)
    refs, coverage, measured = defaultdict(list), defaultdict(set), defaultdict(lambda: defaultdict(list))
    for (model, unit), h in hosts.items():
        if model != cfg.model.name:
            continue
        group, subject = h["kind"], h["subject"]
        if group in GROUPS:
            cuts = [(subject, *c[:-1], (h["history"], h["gold"], c[-1]) if c[-1] else None)
                    for c in reference_cuts(h)]
            refs[group].extend(cuts)
            refs["pooled"].extend(cuts)
        span, fit = paired_cut(h)
        if span:
            key = h["history"], h["gold"], span
            for cohort in (group, "all", *(("pooled",) if group in GROUPS else ())):
                coverage[cohort].add(key)
                if fit is not None:
                    measured[cohort][key].append((subject, fit))

    def count(name, keys, value):
        result.rows.append(estimate_row(name, keys, "count", value))

    def mean(name, keys, values):
        if values:
            subjects, index, weights = subject_weights([s for s, _ in values], e.B, e.seed)
            per = pd.Series(np.bincount(index, [v for _, v in values]) / np.bincount(index), index=subjects)
            draws = subject_draws(per, weights, subjects)
            result.rows.append(sampled(name, keys, "mean", draws, n_units=len(subjects), n_rows=len(values),
                                       B=e.B, seed=e.seed))

    for cohort, rows in refs.items():
        keys = dict(by, cohort=cohort)
        finite = [r for r in rows if r[2] is not None]
        for side, sign in zip(SIDES, (1, -1)):
            mean("signed_displacement", dict(keys, edge=side), [(r[0], r[2]) for r in finite if r[3] == sign])
        for method, data in (("interval", rows), ("midpoint", finite)):
            if not data:
                continue
            n, draws = shift_draws(data, e.B, e.seed, interval=method == "interval")
            for name, d in zip(("calendar_shift", "inward_shift", "shared_loss", "inward_loss", "loss_gap"), draws):
                result.rows.append(sampled(name, dict(keys, fit=method), "interval_fit", d, n_units=n, n_rows=len(data),
                                           B=e.B, seed=e.seed))
        edges = [{r[4] for r in finite if r[3] == s and r[4] is not None} for s in (1, -1)]
        count("paired_reference_fits", keys, len(edges[0] & edges[1]))
    for cohort, keys_covered in coverage.items():
        keys = dict(by, cohort=cohort)
        count("paired_covered", keys, len(keys_covered))
        tenures = [(rows[0][0], np.mean([d for _, d in rows])) for rows in measured[cohort].values()]
        count("paired_measured", keys, len(tenures))
        mean("paired_length_change", keys, tenures)


STAGES = {"analyse": analyse}
