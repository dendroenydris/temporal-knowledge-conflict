"""Same-person comparisons of TempLAMA route shares."""
import numpy as np
import pandas as pd

from src.core.stats import bootstrap_ratios, estimate, percentile_interval
from src.utils.formats import read_json, write_json, write_jsonl

DIRECTIONS = ("person_to_position", "office_to_holder")
PARTS = ["num", "den"]
MIN_PEOPLE = 15


def reference_person(pair):
    return (DIRECTIONS[0], pair["subject"]) if pair["pid"] == "P39" else (DIRECTIONS[1], pair["holders"][0])


def qualification(out, source=None):
    pairs = read_json((source or out) / "pairs.json")
    if source is not None and source != out:
        write_json(out / "pairs.json", pairs)
        write_json(out / "qualification.json", read_json(source / "qualification.json"))
    years = {d: set() for d in DIRECTIONS}
    refs = dict.fromkeys(DIRECTIONS, 0)
    for pair in pairs:
        d, p = reference_person(pair)
        refs[d] += 1
        years[d].add((p, pair["times"][0]))
    a, b = DIRECTIONS
    people = {d: {p for p, _ in v} for d, v in years.items()}
    shared, paired = years[a] & years[b], len(people[a] & people[b])
    ready = paired >= MIN_PEOPLE
    write_json(out / "matched-qualification.json", dict(
        references=refs, people={d: len(v) for d, v in people.items()}, paired_people=paired,
        shared_person_years=len(shared), exact_year_people=len({p for p, _ in shared}),
        minimum_paired_people=MIN_PEOPLE, ready_to_score=ready))
    return pairs, ready


def summary(draws):
    lo, hi = percentile_interval(draws[1:])
    return dict(estimate=draws[0], lo=lo if np.isfinite(draws[0]) else None,
                hi=hi if np.isfinite(draws[0]) else None, usable_bootstrap_draws=int(np.isfinite(draws[1:]).sum()))


def compare(frame, *, query_weighted, B, seed, floor, min_people=MIN_PEOPLE):
    sides = [frame[frame["direction"] == d] for d in DIRECTIONS]
    marginal = {}
    for d, side in zip(DIRECTIONS, sides, strict=True):
        by_person = side.groupby("person")[PARTS]
        per = by_person.sum() if query_weighted else by_person.mean()
        marginal[d] = dict(references=len(side), people=len(per), **summary(bootstrap_ratios(per, B, seed, floor)[:, 0]))

    # Give a person-year one vote per direction even when they held multiple offices.
    yearly = [side.groupby(["person", "year"])[PARTS].mean() for side in sides]
    same_year = yearly[0].index.intersection(yearly[1].index)
    exact = [y.loc[same_year].groupby("person").mean() for y in yearly]
    all_years = [y.groupby("person").mean() for y in yearly]

    def paired(parts):
        both = pd.concat(parts, axis=1, join="inner")
        draws = bootstrap_ratios(both, B, seed, floor) if len(both) >= min_people else np.full((B + 1, 2), np.nan)
        return dict(people=len(both), threshold_met=len(both) >= min_people,
                    shares={d: summary(draws[:, i]) for i, d in enumerate(DIRECTIONS)},
                    difference=summary(draws[:, 0] - draws[:, 1]))

    preferred = paired([e.combine_first(a) for e, a in zip(exact, all_years, strict=True)])
    preferred.update(exact_year_people=len(exact[0]), shared_person_years=len(same_year),
                     fallback_people=preferred["people"] - len(exact[0]))
    return dict(marginal=marginal, paired=preferred, paired_exact_year_only=paired(exact))


def estimate_shares(rows, scores, specs, pairs, e, out):
    # Reuse the route estimands' reference-level components before grouping them by person.
    _, units = estimate(rows, scores, [{**s, "unit": "unit"} for s in specs if s["name"] in e.matched_shares], B=0)
    write_jsonl(out / "estimate_units.jsonl", units)
    metadata = {p["pair"] + ":0": (*reference_person(p), p["times"][0]) for p in pairs}
    reports = {}
    for s in (*e.estimands, *e.access_estimands):
        if s.name not in e.matched_shares:
            continue
        parts = [(*metadata[r["unit"]], r["num"], r["den"]) for r in units
                 if r["estimand"] == s.name and np.isfinite([r["num"], r["den"]]).all()]
        reports[s.name] = compare(pd.DataFrame(parts, columns=["direction", "person", "year", *PARTS]),
                                  query_weighted=s.params.get("per_unit") == "sum", B=int(e.B), seed=int(e.seed),
                                  floor=float(s.params.get("min_abs_mean_denominator", 0)))
    write_json(out / "matched-shares.json", reports)
