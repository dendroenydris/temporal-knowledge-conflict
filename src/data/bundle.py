"""Timelines -> one history per fact plus one annual state per observed year.
Classifies years as singleton, boundary_uncertain, or multivalued_transition; never interpolates gaps."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import PurePath

from . import aliases

COHORT = "layer1_broad_natural"
SINGLETON, BOUNDARY, MULTI = "layer1_observed_singleton", "boundary_uncertain", "multivalued_transition"


@dataclass(frozen=True)
class Bundle:
    histories: list[dict]
    annual_states: list[dict]
    collisions: dict


def build_bundle(source_bytes: bytes, *, source_path_label: str, contract_version: str) -> Bundle:
    """Adapt every timeline line of source_bytes (JSONL) and apply the global alias policy."""
    sha = hashlib.sha256(source_bytes).hexdigest()
    provenance = {"dataset": PurePath(source_path_label).stem, "source_path": source_path_label, "source_sha256": sha}
    histories, states = [], []
    for line_number, line in enumerate(source_bytes.decode("utf-8").splitlines(), 1):
        if line.strip():
            history, annual = _adapt(json.loads(line), {**provenance, "source_line": line_number}, contract_version)
            histories.append(history)
            states.extend(annual)
    if len({h["history_id"] for h in histories}) != len(histories):
        raise ValueError("duplicate fact_id in timelines")
    histories.sort(key=lambda h: h["history_id"])
    states.sort(key=lambda s: (s["history_id"], s["year"]))
    collisions = aliases.audit_collisions(histories, contract_version=contract_version)
    aliases.apply_alias_policy(histories, states, collisions)
    return Bundle(histories, states, collisions)


def identity_catalog(raw_states: list[dict], extra: dict) -> dict[str, dict]:
    """Per QID: canonical = most frequent yearly label (ties: casefold, then raw string)."""
    counts: dict[str, Counter] = {}
    for state in raw_states:
        if len(state["objects"]) != len(state["object_qids"]):
            raise ValueError(f"year {state['year']}: objects/object_qids length mismatch")
        for qid, label in zip(state["object_qids"], state["objects"]):
            counts.setdefault(qid, Counter())[label] += 1
    catalog = {}
    for qid, labels in counts.items():
        canonical = min(labels, key=lambda v: (-labels[v], v.casefold(), v))
        forms = set(labels)
        meta = extra.get(qid) or {}
        forms.update(meta.get("aliases", []))
        if meta.get("canonical"):
            forms.add(meta["canonical"])
            if canonical == qid:          # label was unresolved; take the curated name
                canonical = meta["canonical"]
        catalog[qid] = {"object_id": qid, "canonical": canonical,
                        "aliases": sorted(forms, key=lambda v: (v != canonical, v.casefold(), v)),
                        "alias_source": meta.get("source") if meta else None}
    return catalog


def _value_statuses(raw_states: list[dict]) -> list[str]:
    boundary = set()
    for i in range(1, len(raw_states)):
        a, b = raw_states[i - 1], raw_states[i]
        if (a["year"] + 1 == b["year"] and len(a["object_qids"]) == len(b["object_qids"]) == 1
                and a["object_qids"] != b["object_qids"]):
            boundary |= {i - 1, i}
    return [MULTI if len(s["object_qids"]) != 1 else BOUNDARY if i in boundary else SINGLETON
            for i, s in enumerate(raw_states)]


def _continuity(raw_states: list[dict], missing_years: list[int]) -> str:
    """Reconstructable when gap-free and every multivalue block is one interior handover year [A, B]."""
    if missing_years:
        return "uncertain_gap"
    n, i = len(raw_states), 0
    while i < n:
        if len(raw_states[i]["object_qids"]) <= 1:
            i += 1
            continue
        j = i
        while j + 1 < n and len(raw_states[j + 1]["object_qids"]) > 1:
            j += 1
        if i != j or i == 0 or j == n - 1:
            return "uncertain_multivalue"
        before, after = raw_states[i - 1]["object_qids"], raw_states[j + 1]["object_qids"]
        if (len(before) != 1 or len(after) != 1 or before == after
                or set(raw_states[i]["object_qids"]) != {before[0], after[0]}):
            return "uncertain_multivalue"
        i = j + 1
    return "reconstructed_from_contiguous_observations"


def _runs(raw_states: list[dict], eligible_years: set[int], catalog: dict) -> list[dict]:
    """Maximal stretches of the same single holder; multivalued years are skipped."""
    runs = []
    for state in raw_states:
        if len(state["object_qids"]) != 1:
            continue
        qid = state["object_qids"][0]
        if not runs or runs[-1]["object_id"] != qid:
            runs.append({"run_index": len(runs), "object_id": qid, "canonical": catalog[qid]["canonical"],
                         "observed_years": []})
        runs[-1]["observed_years"].append(state["year"])
    for run in runs:
        years = run["observed_years"]
        run["observed_start_year"], run["observed_end_year"] = min(years), max(years)
        eligible = [y for y in years if y in eligible_years]
        run["eligible_years"] = eligible
        # Anchor: the eligible year closest to the midpoint of the eligible span (earlier on ties).
        mid = (min(eligible) + max(eligible)) / 2 if eligible else None
        run["anchor_year"] = min(eligible, key=lambda y: (abs(y - mid), y)) if eligible else None
    return runs


def _adapt(raw: dict, provenance: dict, contract_version: str) -> tuple[dict, list[dict]]:
    raw_states = sorted(raw["states"], key=lambda s: s["year"])
    if not raw_states:
        raise ValueError(f"{raw['fact_id']}: empty states")
    years = [s["year"] for s in raw_states]
    if len(set(years)) != len(years):
        raise ValueError(f"{raw['fact_id']}: duplicate year")
    catalog = identity_catalog(raw_states, raw.get("identity_aliases") or {})
    missing = sorted(set(range(years[0], years[-1] + 1)) - set(years))
    gaps = []
    for y in missing:
        if gaps and y == gaps[-1]["end"] + 1:
            gaps[-1]["end"] = y
        else:
            gaps.append({"start": y, "end": y})
    continuity = _continuity(raw_states, missing)
    episode_eligible = continuity == "reconstructed_from_contiguous_observations"
    hid = f"layer1:{raw['fact_id']}"
    provenance = {**provenance, "raw_fact_id": raw["fact_id"], "raw_source": raw["source"],
                  "evidence_strength": "wikidata_statement_year_expansion_with_templated_evidence"}
    statuses = _value_statuses(raw_states)
    eligible_years = {s["year"] for s, st in zip(raw_states, statuses) if st == SINGLETON}
    runs = _runs(raw_states, eligible_years, catalog) if episode_eligible else []
    run_of_year = {y: r["run_index"] for r in runs for y in r["observed_years"]}
    anchored = {r["run_index"] for r in runs if r["anchor_year"] is not None}
    gold_ids = {s["object_qids"][0] for s, st in zip(raw_states, statuses) if st == SINGLETON}
    multi_identity = len(gold_ids) >= 2

    annual = []
    for index, (item, status) in enumerate(zip(raw_states, statuses)):
        qids = list(item["object_qids"])
        observed = qids[0] if len(qids) == 1 else None
        ok = status == SINGLETON
        run = run_of_year.get(item["year"])
        annual.append({
            "contract_version": contract_version, "dataset_cohort": COHORT,
            "state_id": f"{hid}:{item['year']}", "history_id": hid,
            "subject_id": raw["subject_qid"], "subject_surface": raw["subject_label"],
            "relation": raw["property_label"], "role": raw["property_label"],
            "year": item["year"], "year_precision": "YEAR",
            "gold_id": observed if ok else None, "observed_value_id": observed,
            "canonical": catalog[observed]["canonical"] if observed else None,
            "aliases": catalog[observed]["aliases"] if observed else [],
            "candidate_ids": qids, "candidate_values": [catalog[q]["canonical"] for q in qids],
            "value_status": status, "external_gold_status": status,
            "single_answer_eligible": ok, "eligibility_semantics": "structural_data_only",
            "e0_data_eligible": ok, "mt_data_eligible": ok, "prompt_eligibility": "not_assessed",
            "e0_experiment_eligible": None, "mt_experiment_eligible": None,
            "e3a_eligible": multi_identity and ok,
            "mj_eligible": ok and run is not None and run in anchored,
            "run_index": run, "episode_index": run,
            "episode_id": f"{hid}__observed-run-{run + 1:02d}" if run is not None else None,
            "k_world": None, "n_episodes": None, "split": None, "model_certification": "not_run",
            "source_ids": [f"layer1:{provenance['source_sha256']}:{provenance['source_line']}:{index}"],
            "layer1_provenance": {**provenance, "raw_state_index": index,
                                  "raw_source_url": item.get("source_url", ""),
                                  "raw_evidence_text": item.get("evidence_text", "")},
        })

    sequence = []
    for item in raw_states:
        if len(item["object_qids"]) == 1 and (not sequence or sequence[-1] != item["object_qids"][0]):
            sequence.append(item["object_qids"][0])
    history = {
        "contract_version": contract_version, "dataset_cohort": COHORT, "history_id": hid,
        "subject_id": raw["subject_qid"], "subject": raw["subject_label"], "subject_surface": raw["subject_label"],
        "relation": raw["property_label"], "role": raw["property_label"],
        "property_pid": raw["property_pid"], "domain": raw["domain"],
        "observed_year_range": {"start": str(min(years)), "start_precision": "YEAR",
                                "end": str(max(years)), "end_precision": "YEAR"},
        "observed_identities": sorted(catalog.values(), key=lambda i: i["object_id"]),
        "K_obs": len(catalog),
        "multivalued_years": [s["year"] for s in raw_states if len(s["object_qids"]) > 1],
        "missing_years": missing, "gap_ranges": gaps, "has_observed_gap": bool(missing),
        "continuity_status": continuity, "episode_eligible": episode_eligible,
        "observed_recurrence": len(sequence) != len(set(sequence)),
        "reconstructed_runs": runs, "N_run_obs": len(runs) if episode_eligible else None,
        "eligibility_semantics": "structural_data_only",
        "e0_data_eligible": bool(eligible_years), "mt_data_eligible": bool(eligible_years),
        "prompt_eligibility": "not_assessed", "e0_experiment_eligible": None, "mt_experiment_eligible": None,
        "e3a_eligible": multi_identity,
        "mj_eligible": episode_eligible and len(runs) >= 2 and any(s["mj_eligible"] for s in annual),
        "eligible_state_counts": {"structural_e0": len(eligible_years), "e3a": sum(s["e3a_eligible"] for s in annual),
                                  "structural_mt": len(eligible_years), "mj": sum(s["mj_eligible"] for s in annual)},
        "layer1_provenance": dict(provenance),
    }
    return history, annual
