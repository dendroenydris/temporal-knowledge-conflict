"""Frozen-frame and full writes, with the adapter block as the sampling unit."""
from src.reanalysis.tables import analyse, config, read


@analyse
def analyse(cfg, result):
    a = cfg.study
    rows = read(a.inputs.readouts)
    rows = rows[rows.model.eq(cfg.model.name) & rows.site.isin(a.sites)].copy()
    rows["write"] = rows.control_of.where(rows.control_of.notna(), rows.arm.str.split("~").str[0])
    rows["control"] = rows.control_kind.notna()
    rows["dose"] = rows.control_kind.isin(("dose", "dose_by_layer"))
    result.add(rows, config(a.estimands))


STAGES = {"analyse": analyse}
