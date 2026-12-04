import numpy as np
import pytest

from src.core.stats import bootstrap_ci, within_subject_slope
from src.reanalysis.comparisons import holm


def test_bootstrap_ci_mean_and_bounds():
    r = bootstrap_ci([0, 1, 1, 0, 1], B=500, seed=1)
    assert r["estimate"] == 0.6 and r["ci"][0] <= 0.6 <= r["ci"][1] and r["n"] == 5
    assert bootstrap_ci([])["estimate"] is None
    assert bootstrap_ci(dict(reversed({"a": 1.0, "b": 4.0, "c": 2.0}.items())), B=50, seed=1) == bootstrap_ci([1.0, 4.0, 2.0], B=50, seed=1)


def test_within_subject_slope_skips_rank_deficient_draws():
    rows = [{"subject_id": s, "x": x, "z": z, "unresolved": float(x > 0)} for s, pts in
            {"a": [(0, 0), (1, 0)], "b": [(0, 1), (1, 0)], "c": [(0, 0), (1, 1)]}.items() for x, z in pts]
    fit = within_subject_slope(rows, lambda r: (r["x"], r["z"]), B=200, seed=1)
    assert abs(fit["estimate"] - 1.0) < 1e-12 and fit["n_bootstrap_used"] < 200   # draws of one subject are singular
    assert all(abs(v - 1.0) < 1e-9 for v in fit["ci"])


def test_within_subject_slope_rejects_a_rank_deficient_design():
    rows = [{"subject_id": s, "x": x, "z": 1.0, "unresolved": y} for s, x, y in
            [("a", 0, 0), ("a", 1, 1), ("b", 0, 1), ("b", 1, 0)]]          # z never varies within a subject
    with pytest.raises(np.linalg.LinAlgError):
        within_subject_slope(rows, lambda r: (r["x"], r["z"]), B=20, seed=1)


def test_within_subject_slope_skips_numerically_singular_draws():
    # each subject alone is rank one; together the two covariates are identifiable
    rows = [{"subject_id": s, "x": x, "z": z, "unresolved": y}
            for s, x, z, y in [("a", 0., 0., 0.), ("a", .1, .3, 1.), ("b", 0., 0., 0.), ("b", .2, .1, 1.)]]
    fit = within_subject_slope(rows, lambda r: (r["x"], r["z"]), B=200, seed=1)
    draws = np.random.default_rng(1).integers(0, 2, size=(200, 2))
    assert fit["n_bootstrap_used"] == int(np.sum(draws[:, 0] != draws[:, 1]))
    assert fit["estimate"] == pytest.approx(4.) and fit["ci"] == pytest.approx([4., 4.])


def test_holm_requires_all_model_comparisons():
    rows = [dict(estimand="lift", family="RQ2", by={"model": model}, p_boot=p)
            for model, p in [("a", .01), ("b", None)]]
    with pytest.raises(ValueError, match="1 distinct model comparisons with finite p values"):
        holm(rows, {"RQ2": 2})
    holm(rows, {"RQ2": 2}, allow_incomplete=True)
    assert all("p_holm" not in row for row in rows)


def test_fitted_route_needs_training_data_but_fixed_route_does_not():
    from src.studies.time_route import CONFLICT, held_out

    cells = {(i, j): np.array([int(i), int(j)]) for i in ("1", "3") for j in ("1", "3")}
    units = {"u": ({}, {}, cells, {}, "s")}
    assert held_out("M_mix", units, CONFLICT) == {}
    assert held_out("M_dir", units, CONFLICT) == {"u": 2.0}
