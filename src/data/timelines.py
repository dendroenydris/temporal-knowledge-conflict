"""Expand Wikidata statements to year-by-year timelines and refresh a fixed fact set."""
from __future__ import annotations

import re
from dataclasses import dataclass

QID = re.compile(r"Q\d+")


@dataclass(frozen=True)
class Statement:
    object_qid: str
    object_label: str
    start_year: int | None
    end_year: int | None


def annual_states(statements: list[Statement], *, years: range) -> list[dict] | None:
    """Expand intervals to annual holder sets sorted by QID (None if empty); `changed_from_prev` compares labels."""
    lo, hi = years.start, years.stop - 1
    by_year: dict[int, dict[str, str]] = {}
    for st in statements:
        # `or`, not `is None`: a year 0 bound counts as open, as in the published timelines.
        for year in range(max(st.start_year or lo, lo), min(st.end_year or hi, hi) + 1):
            label = st.object_label
            if not label or QID.fullmatch(label):
                label = st.object_qid
            by_year.setdefault(year, {})[st.object_qid] = label
    states, previous = [], []
    for year in years:
        if year not in by_year:
            continue
        pairs = sorted(by_year[year].items())
        labels = [label for _, label in pairs]
        states.append({"year": year, "objects": labels, "object_qids": [q for q, _ in pairs],
                       "changed_from_prev": bool(previous) and labels != previous})
        previous = labels
    return states or None


def evidence_sentence(subject: str, relation: str, obj: str, year: int) -> str:
    """Templated evidence text; it is not a quotation from any source."""
    return f"As of {year}, {subject}'s {relation} was {obj}."


def claim_qid(snak: dict) -> str | None:
    value = snak.get("datavalue", {}).get("value", {})
    qid = value.get("id") if isinstance(value, dict) else None
    return qid if isinstance(qid, str) and QID.fullmatch(qid) else None


def _qualifier_year(claim: dict, pid: str) -> int | None:
    values = claim.get("qualifiers", {}).get(pid, [])
    if not values:
        return None
    raw = values[0].get("datavalue", {}).get("value", {}).get("time", "")
    try:
        return int(raw[1:5] if raw.startswith("+") else raw[:4])
    except (ValueError, TypeError):
        return None


def entity_label(entity: dict, fallback: str) -> str:
    return entity.get("labels", {}).get("en", {}).get("value") or fallback


def observations(row: dict, claims: list[dict], entities: dict, *, years: range) -> dict | None:
    """Expand dated claims for the observed-history view."""
    statements = []
    for claim in claims:
        q = claim_qid(claim.get("mainsnak", {}))
        if q:
            statements.append(Statement(q, entity_label(entities.get(q, {}), q),
                                        _qualifier_year(claim, "P580"), _qualifier_year(claim, "P582")))
    states = annual_states(statements, years=years)
    if not states:
        return None
    for state in states:
        state["evidence_text"] = evidence_sentence(row["subject_label"], row["property_label"],
                                                   state["objects"][0], state["year"])
        state["source_url"] = f"https://www.wikidata.org/wiki/{row['subject_qid']}"
    changes = [state["year"] for state in states if state["changed_from_prev"]]
    return {**row, "year_start": states[0]["year"], "year_end": states[-1]["year"], "states": states,
            "change_years": changes, "n_changes": len(changes)}
