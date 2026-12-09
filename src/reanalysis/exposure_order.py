"""Count contrasts within schedules sharing an exposure suffix or terminal run."""
from itertools import combinations

import pandas as pd
from omegaconf import OmegaConf

from src.core.outcomes import margin
from src.reanalysis.tables import analyse, config, read
from src.studies.learning import separation


def schedule_cells(rows, scores, schedules=None):
    """One valid-time strength and separation mean per block and fork arm."""
    dated = rows[rows.form.eq("valid_time") & rows.count_a.notna()].copy()
    dated["strength"] = margin(dated, scores, "A", "B")
    dated["separation"] = separation(dated, scores)
    keys = ["block", "arm", "count_a", "last", "spacing"]
    means = dated.groupby(keys, as_index=False)[["strength", "separation"]].mean()
    if schedules is None:
        schedules = dated[["block", "arm", "sequence"]].drop_duplicates()
    means = means.merge(schedules[["block", "arm", "sequence"]], on=["block", "arm"], how="left", validate="one_to_one")
    seq = means.sequence
    return means.assign(suffix=seq.str[-2:], run=[len(s) - len(s.rstrip(s[-1])) for s in seq],
                        unit=means.block.astype(str))


def matched_count(cells, matches):
    for match, by in matches.items():
        by = list(by)
        for low, high in combinations(sorted(cells.count_a.unique()), 2):
            pair = cells[cells.count_a.isin((low, high))]
            pair = pair[pair.groupby([*by, "block"]).count_a.transform("nunique").eq(2)]
            specs = [dict(name=f"count_{metric}/{match}", statistic="difference", unit="block", by=by,
                          value=f"column:{metric}", arm={"count_a": high}, against={"count_a": low})
                     for metric in ("strength", "separation")]
            yield pair, specs, dict(low=int(low), high=int(high))


@analyse
def analyse(cfg, result):
    a = cfg.study
    rows, scores = read(a.inputs.rows), read(a.inputs.scores, "scores")
    rows = rows[rows.model.eq(cfg.model.name)]
    source = OmegaConf.load(a.inputs.estimands)
    base = [e for e in config(source.estimands) if e["name"] in a.endpoints]
    result.add(rows, base + config(a.estimands), scores, single_interval=False)
    schedules = pd.read_csv(a.inputs.schedules) if a.inputs.schedules else None
    if schedules is not None and a.schedule_model:
        schedules = schedules[schedules.model.eq(a.schedule_model)]
    cells = schedule_cells(rows, scores, schedules)
    for pair, specs, by in matched_count(cells, a.matches):
        result.add(pair, specs, by=by, single_interval=False)


STAGES = {"analyse": analyse}
