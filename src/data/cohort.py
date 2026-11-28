"""Popularity sampling frame (2022 enwiki median daily views, holder-count strata) and stratified SRS."""
from __future__ import annotations

import calendar
import random
import statistics
import urllib.parse
from functools import cache
from typing import Callable

from src.data.wikimedia import Client

STRATA = ("2", "3-5", "6+")      # fixed order; it fixes the random draw sequence
MONTHS = [f"2022{m:02d}0100" for m in range(1, 13)]
PAGEVIEW_URL = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia.org/"
                "all-access/user/{article}/monthly/2022010100/2022123100")

Pageviews = Callable[[str, str], dict]               # (subject QID, title) -> {"http_status", "body"}


def stratum(k: int) -> str:
    return "2" if k == 2 else "3-5" if k <= 5 else "6+"


def popularity(record: dict) -> tuple[str, float | None]:
    if record["http_status"] == 404:
        return "no_2022_pageviews_for_current_title", None
    items = sorted(record["body"]["items"], key=lambda x: x["timestamp"])
    if [x["timestamp"] for x in items] != MONTHS:
        return "incomplete_2022_months", None
    return "complete", statistics.median(x["views"] / calendar.monthrange(2022, m)[1] for m, x in enumerate(items, 1))


def frame(census: dict, histories: list[dict], pageviews: Callable) -> list[dict]:
    """One row per census subject, sorted by subject ID. Column order is the CSV column order."""
    surface = {h["history_id"]: h["subject_surface"] for h in histories}
    split = {r["subject_id"]: r["split"] for r in census["recall-schedule.jsonl"]}
    banks: dict[str, list[dict]] = {}
    for bank in census["candidate-inventory.jsonl"]:
        banks.setdefault(bank["subject_id"], []).append(bank)
    subjects = sorted(banks)
    rows = []
    for qid in subjects:
        k = max(len(b["historical"]) for b in banks[qid])
        title, status, value = pageviews(qid)
        rows.append({"subject_id": qid, "subject_surface": surface[banks[qid][0]["history_id"]],
                     "history_ids": "|".join(sorted(b["history_id"] for b in banks[qid])),
                     "historical_candidate_count_max": k, "candidate_stratum": stratum(k),
                     "existing_split": split[qid], "enwiki_current_title": title,
                     "pageview_status": status, "median_daily_views_2022": "" if value is None else value})
    return rows


def eligible(frame_rows: list[dict], *, threshold: float) -> list[dict]:
    return [r for r in frame_rows
            if r["pageview_status"] == "complete" and float(r["median_daily_views_2022"]) > threshold]


def sample(frame_rows: list[dict], *, threshold: float, seed: int, per_stratum_target: int,
           total: int) -> tuple[list[dict], dict]:
    """Stratified SRS; unfilled stratum seats spill over in STRATA order until total."""
    pool = eligible(frame_rows, threshold=threshold)
    groups = {h: [r for r in pool if r["candidate_stratum"] == h] for h in STRATA}
    if len(pool) < total:
        raise ValueError(f"only {len(pool)} eligible subjects for a sample of {total}")
    quota = {h: min(per_stratum_target, len(g)) for h, g in groups.items()}
    while sum(quota.values()) < total:
        for h, g in groups.items():
            if quota[h] < len(g) and sum(quota.values()) < total:
                quota[h] += 1
    rng = random.Random(seed)
    selected = []
    for h, g in groups.items():
        for r in rng.sample(g, quota[h]):
            selected.append({**r, "inclusion_probability": quota[h] / len(g), "design_weight": len(g) / quota[h]})
    selected.sort(key=lambda r: r["subject_id"])
    return selected, {h: {"eligible": len(g), "sampled": quota[h]} for h, g in groups.items()}


def census_remainder(frame_rows: list[dict], selected: list[dict], *, threshold: float) -> list[dict]:
    """Eligible subjects not in the sample; together with it they are a census of the eligible frame."""
    taken = {r["subject_id"] for r in selected}
    return [{**r, "inclusion_probability": 1.0, "design_weight": 1.0}
            for r in eligible(frame_rows, threshold=threshold) if r["subject_id"] not in taken]


def below_threshold(frame_rows: list[dict], *, threshold: float) -> list[dict]:
    """Frame subjects outside the eligible frame (dev pool, disjoint from sample/census)."""
    taken = {r["subject_id"] for r in eligible(frame_rows, threshold=threshold)}
    return [r for r in frame_rows if r["subject_id"] not in taken]


def live_pageviews(*, client: Client) -> Pageviews:
    @cache
    def get(article):
        return client.get(PAGEVIEW_URL.format(article=article), service="Pageviews", timeout=25, allow_404=True)

    def pageviews(qid, title):
        return get(urllib.parse.quote(title.replace(" ", "_"), safe=""))
    return pageviews
