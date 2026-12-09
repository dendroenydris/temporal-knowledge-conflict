"""Route cube contrasts for repair and transfer, with exact-gap main comparators."""
from collections import defaultdict

from omegaconf import OmegaConf

from src.core.stats import divide
from src.reanalysis.tables import analyse, config, sampled, subject_weights
from src.studies.time_route import read_directions


def gap_differences(units, B, seed):
    groups = defaultdict(dict)
    for r in units:
        by = dict(r["by"])
        stratum = by.pop("stratum")
        groups[r["estimand"], tuple(by.items()), stratum][r["unit"]] = r
    for (name, by, stratum), case in groups.items():
        main = groups.get((name, by, "main"))
        if stratum == "main" or not main:
            continue
        subjects = sorted(main.keys() | case.keys())
        _, _, W = subject_weights(subjects, B, seed, [(s in case, s in main) for s in subjects])

        def draws(group):
            ratio = "num" in next(iter(group.values()))
            num = [group.get(s, {}).get("num" if ratio else "value", 0.) for s in subjects]
            den = [group.get(s, {}).get("den", 0.) if ratio else int(s in group) for s in subjects]
            return divide(W @ num, W @ den)

        d = draws(case) - draws(main)
        yield sampled(name, dict(by, stratum=stratum), "difference_from_main", d, n_units=len(subjects), B=B, seed=seed)


@analyse
def analyse(cfg, result):
    a = cfg.study
    rows, scores = read_directions(a.inputs.rows, a.inputs.scores)
    rows = rows[rows.form.eq(a.form) & rows.model.eq(cfg.model.name)]
    native = rows[rows.arm.eq("native")].set_index("unit")
    gap = (native.time - native.source_time).abs()
    source = OmegaConf.load(a.inputs.estimands)
    specs = [e for e in config(source.estimands) if e["name"] in a.endpoints]
    selections = [("all", native.index)]
    for g in a.gaps:
        selections.extend(((f"at_most_{g}", gap[gap.le(g)].index), (f"exact_{g}", gap[gap.eq(g)].index)))
    for label, selected in selections:
        part = rows[rows.unit.isin(selected)]
        units = result.add(part, specs, scores[scores.row.isin(part.row)], run={"model": cfg.model.name},
                           by={"gap": label}, single_interval=False)
        if label != "all":
            result.rows.extend(gap_differences(units, a.B, a.seed))


STAGES = {"analyse": analyse}
