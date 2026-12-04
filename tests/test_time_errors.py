import pandas as pd
import pytest

from src.core import table
from src.data.history import HistorySupport
from src.reanalysis.answer_classes import time_errors
from src.reanalysis.time_errors import COLUMNS, time_error_rows


def history(key, subject, relation, **holders):
    intervals = {q: [dict(start=start, end=end) for start, end in spans] for q, spans in holders.items()}
    return HistorySupport(key, subject, relation, {}, tuple(holders), intervals)


def annual(h, year, cls, *ids, form="year_first", **extra):
    return dict(study="answers", model="test", unit=f"{h.history_id}:{year}:{form}", history=h.history_id,
                subject=h.subject_id, time=year, form=form, arm="native", role="native", state_kind="annual",
                presentation_class=cls, endorsed=list(ids), primary_applicable=[], primary_uncertain=[], **extra)


def test_time_errors_use_matching_tenures_and_baseline_cohorts():
    a = history("a", "A", "P", own=[(2000, 2002), (2002, 2004)], unclear=[(None, None)])
    b = history("b", "B", "P", named=[(2000, 2000), (2000, 2001)], b_holder=[(2002, None)])
    c = history("c", "C", "P", named=[(2002, 2004)], c_holder=[(2000, 2001)])
    different_relation = history("d", "A", "R", named=[(2000, 2004)])
    rows = [
        annual(a, 2001, "other_subject", "named"),
        annual(a, 2001, "other_relation", "named", form="year_last"),
        annual(a, 2002, "refusal"),
        annual(a, 1999, "unsupported_name"),
        annual(a, 2003, "unsupported_name", technical=True),
        annual(a, 2004, "unsupported_name", excluded=True),
        annual(b, 2000, "correct", "named"),
        annual(b, 2004, "correct", "b_holder", form="year_last"),
        annual(c, 2003, "correct", "named"),
        annual(c, 1999, "unsupported_name"),
    ]
    records = list(time_error_rows(rows, {h.history_id: h for h in (a, b, c, different_relation)},
                                   ("year_first", "year_last")))
    table.check(records, "rows", COLUMNS)
    by_key = {(r["question"], r["unit"]): r for r in records}
    other_subject = by_key["same_period", rows[0]["unit"]]
    assert other_subject["contemporaneous"] == .5
    assert other_subject["chance_uniform"] == .5
    assert other_subject["chance_weighted_closed"] == pytest.approx(.4)
    assert other_subject["chance_model_prior"] == .25
    assert other_subject["excess_model_prior"] == .25
    other_relation = by_key["same_period", rows[1]["unit"]]
    assert other_relation["contemporaneous"] == 1
    assert "chance_model_prior" not in other_relation
    assert by_key["position", rows[0]["unit"]]["stratum"] == "inside"
    assert by_key["position", rows[0]["unit"]]["coverage"] is None
    assert by_key["position", rows[3]["unit"]]["stratum"] is None
    assert by_key["position", rows[9]["unit"]]["stratum"] == "before"
    assert ("position", rows[2]["unit"]) not in by_key
    assert by_key["year_slope", rows[2]["unit"]]["coverage"] == 3
    assert by_key["year_slope", rows[3]["unit"]]["unsupported"] == 1
    assert not {rows[4]["unit"], rows[5]["unit"]} & {r["unit"] for r in records}


def test_time_error_rows_feed_the_year_slope_and_position_estimates():
    h = history("h", "S", "P", old=[(2000, 2000)], new=[(2002, 2002)])
    rows = [annual(h, 1999, "unsupported_name"), annual(h, 2000, "correct", "old"),
            annual(h, 2001, "correct", "old"), annual(h, 2002, "correct", "new")]
    records = list(time_error_rows(rows, {"h": h}, ("year_first", "year_last")))
    data = pd.DataFrame.from_records(records, columns=[*table.ROWS, *COLUMNS])
    results = {r["estimand"]: r for r in time_errors(data, [], B=16, seed=7)}
    assert results["position/outside_minus_inside"]["estimate"] == .5
    assert results["position/year_slope"]["estimate"] == pytest.approx(-.25)
    assert results["position/year_slope"]["n_rows"] == 4
