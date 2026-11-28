import pytest

from src.data import cohort
from src.utils.formats import csv_bytes


def _record(views):
    return {"http_status": 200, "body": {"items": [{"timestamp": m, "views": v} for m, v in zip(cohort.MONTHS, views)]}}


def test_popularity_median_of_daily_rate_and_missing_is_not_zero():
    status, value = cohort.popularity(_record([31 * 10, 28 * 10] + [30 * 20] * 10))
    assert status == "complete" and value == pytest.approx(20.0, abs=1.0)
    assert cohort.popularity({"http_status": 404, "body": {}}) == ("no_2022_pageviews_for_current_title", None)
    assert cohort.popularity(_record([1] * 11))[0] == "incomplete_2022_months"


def test_frame_rows_and_csv_format():
    census = {"recall-schedule.jsonl": [{"subject_id": "Q1", "split": "discovery"}, {"subject_id": "Q2", "split": "held_out"}],
              "candidate-inventory.jsonl": [{"subject_id": "Q1", "history_id": "h1", "historical": [1, 2, 3]},
                                            {"subject_id": "Q2", "history_id": "h2", "historical": [1, 2]}]}
    histories = [{"history_id": "h1", "subject_surface": "One"}, {"history_id": "h2", "subject_surface": "Two"}]
    rows = cohort.frame(census, histories, lambda qid: {"Q1": ("One", "complete", 100.0),
                                     "Q2": ("", "no_enwiki_sitelink", None)}[qid])
    assert rows[0]["candidate_stratum"] == "3-5" and rows[0]["pageview_status"] == "complete"
    assert rows[1]["pageview_status"] == "no_enwiki_sitelink" and rows[1]["median_daily_views_2022"] == ""
    assert csv_bytes(rows).split(b"\r\n")[0].startswith(b"subject_id,subject_surface,history_ids")


def test_sample_spills_unfilled_quota_and_weights_sum_to_supply():
    rows = [{"subject_id": f"Q{i:03d}", "candidate_stratum": s, "pageview_status": "complete",
             "median_daily_views_2022": 50.0} for i, s in enumerate(["2"] * 10 + ["3-5"] * 10 + ["6+"] * 2)]
    selected, strata = cohort.sample(rows, threshold=30, seed=1, per_stratum_target=4, total=12)
    assert strata == {"2": {"eligible": 10, "sampled": 5}, "3-5": {"eligible": 10, "sampled": 5},
                      "6+": {"eligible": 2, "sampled": 2}}
    for h, spec in strata.items():
        assert sum(r["design_weight"] for r in selected if r["candidate_stratum"] == h) == pytest.approx(spec["eligible"])
    again, _ = cohort.sample(rows, threshold=30, seed=1, per_stratum_target=4, total=12)
    assert again == selected
    rest = cohort.census_remainder(rows, selected, threshold=30)
    assert len(rest) == 10 and all(r["design_weight"] == 1.0 for r in rest)


def test_below_threshold_is_the_frame_outside_the_eligible_frame():
    rows = [{"subject_id": "A", "pageview_status": "complete", "median_daily_views_2022": "31"},
            {"subject_id": "B", "pageview_status": "complete", "median_daily_views_2022": "30"},
            {"subject_id": "C", "pageview_status": "missing", "median_daily_views_2022": "99"}]
    assert [r["subject_id"] for r in cohort.below_threshold(rows, threshold=30)] == ["B", "C"]
