"""Tests of declared comparisons from other studies' estimate units."""
from collections import defaultdict
from pathlib import Path

import numpy as np
from statsmodels.stats.multitest import multipletests

from src.reanalysis.tables import analyse, config
from src.core.stats import (
    SIGNFLIP_ESTIMATORS,
    bootstrap_p,
    comparison_distribution,
    estimate_row,
    percentile_interval,
    signflip_interval,
    signflip_p,
)
from src.utils.formats import read_jsonl
from src.utils.hashing import seeded_int
from src.utils.paths import study_run


def source_units(root, source, model):
    """{form: ({unit: row}, {unit: row of the subtracted estimand} | None)} of a source's estimand in the cell its
    `by` selects; units from <root>/<study>/<model>/estimate_units.jsonl, or <root>/<study>/estimate_units.jsonl for
    a study pooled over models (cells carry the model)."""
    pooled = Path(root) / source["study"] / "estimate_units.jsonl"
    path = pooled if pooled.is_file() else study_run(root, source["study"], model) / "estimate_units.jsonl"
    names = {source["estimand"], source.get("minus")} - {None}
    picked = defaultdict(lambda: defaultdict(dict))
    for row in read_jsonl(path) if path.is_file() else ():
        by = row["by"]
        if row["estimand"] in names and by.get("model", model) == model and all(
                by.get(k) == v for k, v in source.get("by", {}).items()):
            form = by.get("form", "pooled")
            if row["unit"] in picked[form][row["estimand"]]:
                raise ValueError(f"duplicate estimate unit: {source['estimand']}, {model}, {form}, {row['unit']}")
            picked[form][row["estimand"]][row["unit"]] = row
    return {form: (rows.get(source["estimand"], {}), rows.get(source["minus"], {}) if "minus" in source else None)
            for form, rows in picked.items()}


def comparison_units(rows, minus):
    first = next(iter(rows.values()))
    if "draws" in first:
        if len(rows) != 1 or minus is not None:
            raise ValueError("precomputed comparisons require one row and no subtraction")
        point = first["value"] if "value" in first else first["point"]
        return dict(estimator="precomputed", estimate=point, draws=first["draws"], n=first.get("n"))
    if "scores" in first:
        if minus is not None:
            raise ValueError("AUROC comparisons do not support subtraction")
        return dict(estimator="auroc", subjects=[u for u, r in rows.items() for _ in r["scores"]],
                    scores=[x for r in rows.values() for x in r["scores"]],
                    labels=[y for r in rows.values() for y in r["labels"]])
    if minus is not None:
        pairs = [(r, minus[u]) for u, r in rows.items() if u in minus]
        if "num" in first:
            a1, b1, a2, b2 = ([pair[i][k] for pair in pairs]
                              for i, k in ((0, "num"), (0, "den"), (1, "num"), (1, "den")))
            return dict(estimator="ratio_diff", a1=a1, b1=b1, a2=a2, b2=b2)
        return dict(values=[a["value"] - b["value"] for a, b in pairs], weights=None, strata=None)
    if "num" in first:
        num, den = ([r[key] for r in rows.values()] for key in ("num", "den"))
        if "stratum" in first:
            return dict(values=[a / b for a, b in zip(num, den, strict=True)], weights=den,
                        strata=[r["stratum"] for r in rows.values()])
        return dict(estimator="ratio", num=num, den=den)
    return dict(values=[r["value"] for r in rows.values()],
                weights=[r["weight"] for r in rows.values()] if "weight" in first else None,
                strata=[r["stratum"] for r in rows.values()] if "stratum" in first else None)


def compare(root, specs, sources, *, B, seed):
    result = []
    for spec in specs:
        name, null = spec["name"], spec["null_value"]
        for model in spec["models"]:
            source = sources[spec["units"]]
            source = {**source, **source.get("by_model", {}).get(model, {})}
            found = source_units(root, source, model)
            if not found:
                result.append(estimate_row(name, dict(model=model, form="pooled"), "comparison", None, null=null,
                                       check=spec.get("related_to") is not None, family=spec.get("family")))
            for form, (selected, minus) in sorted(found.items()):
                if minus is not None and not (selected.keys() & minus.keys()):
                    raise ValueError(f"{name} ({model}, {form}) has no paired units")
                selected = dict(sorted(selected.items()))
                units = comparison_units(selected, minus)
                if spec.get("sign") == -1:
                    key = "num" if "num" in units else "values"
                    units[key] = [-v for v in units[key]]
                paired = spec.get("paired", True)
                if paired and units.get("estimator", "mean") not in SIGNFLIP_ESTIMATORS:
                    raise ValueError(f"{name} ({model}, {form}) has no sign-flip estimator")
                draw_seed = seeded_int(seed, name, model, form, digits=16)
                rng = np.random.default_rng(draw_seed)
                point, draws, n = comparison_distribution(units, rng, B=B)
                ci = percentile_interval(draws)
                if spec.get("interval_width") and ci[0] is not None and paired:
                    exact = signflip_interval(units)
                    if exact[0] is not None and exact[1] > exact[0]:
                        result.append(estimate_row(name + "/signflip_interval", dict(model=model, form=form), "mean",
                                               point, exact, n_units=n, family=None))
                        result.append(estimate_row(name + "/relative_width_reduction", dict(model=model, form=form),
                                               "ratio", 1 - (ci[1] - ci[0]) / (exact[1] - exact[0]),
                                               n_units=n, family=None))
                p = bootstrap_p(draws, null) if ci[0] is not None else None
                flip, method = signflip_p(units, rng, null, B=B) if paired and n else (None, None)
                draw_count = B
                finite_count = int(np.isfinite(draws).sum())
                if units.get("estimator") == "precomputed":
                    source_row = next(iter(selected.values()))
                    draw_count, draw_seed = source_row.get("B"), source_row.get("seed")
                    if draw_count is not None and len(draws) > draw_count:
                        raise ValueError(f"{name}: more saved draws than requested")
                    if source_row.get("B_finite", finite_count) != finite_count:
                        raise ValueError(f"{name}: saved finite draw count disagrees with draws")
                result.append(estimate_row(name, dict(model=model, form=form), units.get("estimator", "mean"), point,
                                       ci, n_units=None if n is None else int(n), unit=source["unit"], p_boot=p,
                                       p_signflip=flip, signflip_method=method, null=null,
                                       check=spec.get("related_to") is not None, family=spec.get("family"), B=draw_count,
                                       B_finite=finite_count, seed=draw_seed))
    return result


def holm(result, family_sizes, *, allow_incomplete=False):
    """Add p_holm: the bootstrap p adjusted within each family."""
    families = defaultdict(list)
    for row in result:
        if row["family"] is not None:
            families[row["family"]].append(row)
    for family in families.keys() | family_sizes.keys():
        tests = families[family]
        expected = family_sizes.get(family)
        valid = {(r["estimand"], r["by"]["model"]) for r in tests
                 if r.get("p_boot") is not None and np.isfinite(r["p_boot"])}
        if len(valid) != expected or len(tests) != expected:
            if allow_incomplete:
                continue
            raise ValueError(f"{family}: expected {expected} primary comparisons, found {len(tests)} rows "
                             f"and {len(valid)} distinct model comparisons with finite p values")
        for r, p in zip(tests, multipletests([r["p_boot"] for r in tests], method="holm")[1]):
            r["p_holm"] = float(p)


@analyse
def analyse(cfg, result):
    a = cfg.study
    if not Path(a.inputs.studies).is_dir():
        raise NotADirectoryError(f"study.inputs.studies: {a.inputs.studies}")
    result.rows = compare(a.inputs.studies, config(a.comparisons) + config(a.checks), config(a.sources), B=a.B, seed=a.seed)
    unavailable = [f"{r['estimand']} ({r['by']['model']})" for r in result.rows if r["statistic"] == "comparison"]
    if unavailable and not cfg.get("require_study_units"):
        raise ValueError("Missing estimate units for: " + ", ".join(unavailable))
    holm(result.rows, config(a.family_sizes), allow_incomplete=bool(cfg.get("require_study_units")))
    result.extra = dict(p_boot=float, p_signflip=float, p_holm=float, signflip_method=str, null=float,
                                  check=bool, family=str, B_finite=int)


STAGES = {"analyse": analyse}
