"""Tests of declared comparisons from other studies' estimate units."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.reanalysis.tables import config, estimate, write
from src.reanalysis.models import percentile_interval
from src.core.stats import SIGNFLIP_ESTIMATORS, bootstrap_p, comparison_distribution, signflip_p
from src.utils.formats import read_jsonl
from src.utils.hashing import seeded_int


def source_units(root, source, model):
    """{form: ({unit: row}, {unit: row of the subtracted estimand} | None)} of a source's estimand in the cell its
    `by` selects; units from <root>/<study>/<model>/estimate_units.jsonl, or <root>/<study>/estimate_units.jsonl for
    a study pooled over models (cells carry the model)."""
    pooled = Path(root) / source["study"] / "estimate_units.jsonl"
    path = pooled if pooled.is_file() else Path(root) / source["study"] / model / "estimate_units.jsonl"
    if not path.is_file():
        family, _, name = source["study"].partition("/")
        if family in ("answers", "context"):
            path = Path(root) / name / model / "estimate_units.jsonl"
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
    pooled_rng = np.random.default_rng(seed)
    for spec in specs:
        name, null = spec["name"], spec["null_value"]
        for model in spec["models"]:
            source = sources[spec["units"]]
            source = {**source, **source.get("by_model", {}).get(model, {})}
            found = source_units(root, source, model)
            if not found:
                result.append(estimate(name, dict(model=model, form="pooled"), "comparison", None, null=null,
                                       check=spec.get("related_to") is not None))
            for form, (selected, minus) in sorted(found.items()):
                if minus is not None and not (selected.keys() & minus.keys()):
                    raise ValueError(f"{name} ({model}, {form}) has no paired units")
                units = comparison_units(selected, minus)
                if spec.get("sign") == -1:
                    key = "num" if "num" in units else "values"
                    units[key] = [-v for v in units[key]]
                paired = spec.get("paired", True)
                if paired and units.get("estimator", "mean") not in SIGNFLIP_ESTIMATORS:
                    raise ValueError(f"{name} ({model}, {form}) has no sign-flip estimator")
                rng = pooled_rng if form == "pooled" else np.random.default_rng(
                    seeded_int(seed, name, model, form, digits=16))
                point, draws, n = comparison_distribution(units, rng, B=B)
                ci = percentile_interval(draws)
                p = bootstrap_p(draws, null) if ci[0] is not None else None
                flip, method = signflip_p(units, rng, null, B=B) if paired and n else (None, None)
                result.append(estimate(name, dict(model=model, form=form), units.get("estimator", "mean"), point,
                                       ci, n_units=None if n is None else int(n), unit=source["unit"], p_boot=p,
                                       p_signflip=flip, signflip_method=method, null=null,
                                       check=spec.get("related_to") is not None, B=B, seed=seed))
    return result


def analyse(cfg, out):
    a = cfg.study
    result = compare(a.inputs.studies, config(a.comparisons) + config(a.checks), config(a.sources), B=a.B, seed=a.seed)
    write(out, result, extra=dict(p_boot=float, p_signflip=float, signflip_method=str, null=float, check=bool))


STAGES = {"analyse": analyse}
