"""Rebind prompt materials to support tiers: keep prompt ids/text, update gold/eligibility/applicability, and filter inventory/recognition."""
from __future__ import annotations

from src.data.history import HistorySupport, unevaluable

ELIGIBLE = "layer1_observed_singleton"


def eligibility(year: dict | None, tier: str) -> tuple[str | None, bool, str]:
    """(gold_id, single_answer_eligible, value_status): eligible iff one applicable holder and no uncertain one."""
    if year is None:
        return None, False, "no_dated_evidence"
    applicable, incumbent, uncertain = set(year["candidate_ids"]), set(year["incumbent_ids"]), set(year["uncertain_ids"])
    if tier == "incumbent":
        applicable, uncertain = applicable | incumbent, uncertain - applicable - incumbent
    else:
        uncertain = (uncertain | incumbent) - applicable
    status = ("no_dated_evidence" if not applicable else "multivalued_transition" if len(applicable) > 1
              else "applicability_uncertain" if uncertain else ELIGIBLE)
    ok = status == ELIGIBLE
    return (next(iter(applicable)) if ok else None), ok, status


def valid_recognition(rows, applicability: dict, holders: dict) -> list[dict]:
    """Keep recognition pairs whose true holder is applicable that year and whose foil is not a holder of the history."""
    by_id = {r["prompt_id"]: r for r in rows}
    keep = set()
    for r in rows:
        if not r["assertion_true"] or r["candidate_id"] not in applicability.get(r["state_id"], {}).get("applicable_ids", []):
            continue
        foil = by_id.get(r["matched_prompt_id"]) if r["matched_prompt_id"] else None
        if foil is not None and foil["candidate_id"] in holders.get(r["history_id"], ()):
            continue
        keep.add(r["prompt_id"])
        if foil is not None:
            keep.add(foil["prompt_id"])
    return [r for r in rows if r["prompt_id"] in keep]


def unasked_holders(recognition, applicability: dict) -> dict[str, list[str]]:
    """state_id -> its applicable holders no true recognition statement asks about (states with none left out)."""
    asked = {(r["state_id"], r["candidate_id"]) for r in recognition if r["assertion_true"]}
    return {sid: missing for sid, app in applicability.items()
            for missing in [[q for q in app["applicable_ids"] if (sid, q) not in asked]] if missing}


def _year(support: HistorySupport | None, year: int) -> dict | None:
    s = support.years.get(year) if support else None
    return None if s is None else {"candidate_ids": list(s.applicable), "uncertain_ids": list(s.uncertain),
                                   "incumbent_ids": list(s.incumbent)}


def rebind(annual, inventory, recognition, supports: dict[str, HistorySupport], catalog: dict, *, tier: str) -> dict:
    """Rebound copies of annual, inventory, and recognition schedules, plus unasked applicable holders."""
    annual = [dict(r) for r in annual]
    holders = {h: list(supports[h].holders) if h in supports else []
               for h in {r["history_id"] for r in annual + list(inventory)}}
    applicability = {}
    for r in annual:
        support = supports.get(r["history_id"])
        year = _year(support, int(r["state_id"].rsplit(":", 1)[1]))
        gold, ok, status = eligibility(year, tier)
        r.update(single_answer_eligible=ok, e0_data_eligible=ok, mt_data_eligible=ok, value_status=status,
                 external_gold_status=status, observed_value_id=gold,
                 candidate_ids=sorted(year["candidate_ids"]) if year else [],
                 uncertain_ids=sorted(set(year["uncertain_ids"]) | set(year["incumbent_ids"])) if year else [],
                 incumbent_ids=sorted(year["incumbent_ids"]) if year else [])
        if r["template_id"] != "Pn":
            r["gold_id"] = gold
            r["applicability"] = support.applicability(r["year"], tier) if support else unevaluable(tier)
            if r["template_id"] == "P0":
                applicability[r["state_id"]] = r["applicability"]
    rebound_inventory = []
    for r in inventory:
        own = holders[r["history_id"]]
        historical_ids = set(own)
        historical = [{"candidate_id": q, "canonical": catalog[q]["canonical"], "subject_id": r["subject_id"],
                       "history_id": r["history_id"],
                       "surface_status": "qid_only" if catalog[q]["canonical"] == q else "canonical"} for q in own]
        foils = [f for f in r["foils"] if f["candidate_id"] not in historical_ids]
        rebound_inventory.append({**r, "historical": historical, "foils": foils,
                                  "matched_control_complete": len(foils) >= len(historical)})
    kept = [dict(r, oracle_tier=tier) for r in valid_recognition(recognition, applicability, holders)]
    return {"annual": annual, "inventory": rebound_inventory, "recognition": kept,
            "recognition_missing": unasked_holders(kept, applicability)}
