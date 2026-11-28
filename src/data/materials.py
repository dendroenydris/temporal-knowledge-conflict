"""Prompt materials from a bundle: annual (P0/P1/Pn), recall, and recognition schedules, inventory, and dictionary.
Also provides `load_materials` and `run_units` to read saved selections back in run order."""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from pathlib import Path

from src.data import prompts
from src.utils.formats import read_json, read_jsonl

from . import aliases

APPLICABILITY_VERSION = "annual-applicability-v1"


def subject_splits(subjects, *, reserved: set[str]) -> dict[str, str]:
    """Subjects not reserved ordered by sha256 of the ID: first half discovery, rest held-out."""
    ordered = sorted(set(subjects) - reserved, key=lambda s: hashlib.sha256(s.encode()).hexdigest())
    half = len(ordered) // 2
    return {s: "discovery" if i < half else "held_out" for i, s in enumerate(ordered)}


def applicability(states: list[dict]) -> dict[str, dict]:
    """Per-state applicable holders and adjacent-year boundary-uncertain holders."""
    by_history = defaultdict(dict)
    for s in states:
        by_history[s["history_id"]][s["year"]] = s
    result = {}
    for years in by_history.values():
        for year, s in years.items():
            applicable = set(s["candidate_ids"])
            uncertain = set()
            if len(applicable) == 1:
                for n in (years.get(year - 1), years.get(year + 1)):
                    ids = set(n["candidate_ids"]) if n else set()
                    if len(ids) == 1 and ids != applicable:
                        uncertain |= ids
            result[s["state_id"]] = {"oracle_version": APPLICABILITY_VERSION, "applicable_ids": sorted(applicable),
                                     "uncertain_ids": sorted(uncertain), "evaluable": bool(applicable)}
    return result


def build_materials(bundle, *, reserved: set[str], foil_seed_key: str, dictionary_tag: str, templates: dict,
                    with_splits: bool = True) -> dict:
    """Full census of subjects not reserved (output file name -> rows/dict); with_splits=False leaves split None."""
    histories = [h for h in bundle.histories if h["subject_id"] not in reserved]
    states = [s for s in bundle.annual_states if s["subject_id"] not in reserved]
    by_id = {h["history_id"]: h for h in histories}
    splits = defaultdict(lambda: None)
    if with_splits:
        splits.update(subject_splits({h["subject_id"] for h in histories}, reserved=reserved))
    oracle = applicability(states)

    candidates, pools = {}, defaultdict(list)
    for h in histories:
        items = [{"candidate_id": i["object_id"], "canonical": i["canonical"], "subject_id": h["subject_id"],
                  "history_id": h["history_id"],
                  "surface_status": "qid_only" if re.fullmatch(r"Q\d+", i["canonical"]) else "canonical"}
                 for i in h["observed_identities"]]
        candidates[h["history_id"]] = sorted(items, key=lambda r: r["candidate_id"])
        pools[(h["property_pid"], h["role"])].extend(items)

    foil_pool = {}
    for h in histories:
        # Foils for h: same-relation identities of other subjects that never hold for h,
        # one entry per identity (the one from the smallest history_id).
        own = {c["candidate_id"] for c in candidates[h["history_id"]]}
        unique = {}
        for row in sorted(pools[(h["property_pid"], h["role"])], key=lambda r: (r["history_id"], r["candidate_id"])):
            if row["subject_id"] != h["subject_id"] and row["candidate_id"] not in own:
                unique.setdefault(row["candidate_id"], row)
        foil_pool[h["history_id"]] = list(unique.values())

    def rank(hid, state_id, answer_id):
        """Deterministic pseudo-random foil order for one (history, state, answer) slot."""
        def key(row):
            text = f"{foil_seed_key}|{hid}|{state_id}|{answer_id}|{row['candidate_id']}"
            return hashlib.sha256(text.encode()).hexdigest(), row["candidate_id"]
        return key

    inventory, recall = [], []
    for h in sorted(histories, key=lambda r: r["history_id"]):
        hid, own = h["history_id"], candidates[h["history_id"]]
        bank = sorted(foil_pool[hid], key=rank(hid, "", ""))[:len(own)]
        inventory.append({"history_id": hid, "subject_id": h["subject_id"], "property_pid": h["property_pid"],
                          "historical": own, "foils": bank, "matched_control_complete": len(bank) == len(own)})
        recall.append({"prompt_id": f"{hid}:recall", "history_id": hid, "subject_id": h["subject_id"],
                       "state_id": None, "year": None, "template_id": "recall", "property_pid": h["property_pid"],
                       "text": prompts.recall_question(templates, h["property_pid"], role=h["role"],
                                                       subject=h["subject_surface"]),
                       "split": splits[h["subject_id"]]})

    schedule, recognition = [], []
    # States are ordered by sha256(subject_id) so that a prefix of the schedule mixes subjects.
    for s in sorted(states, key=lambda r: (hashlib.sha256(r["subject_id"].encode()).hexdigest(),
                                           r["history_id"], r["state_id"])):
        h = by_id[s["history_id"]]
        pid, hid, sid = h["property_pid"], h["history_id"], s["state_id"]
        for form in prompts.FORMS:
            row = {**s, "property_pid": pid, "template_id": form, "prompt_id": f"{sid}:{form}",
                   "text": prompts.relation_text(templates, form, pid, role=h["role"], subject=s["subject_surface"],
                                                 year=s["year"]),
                   "applicability": oracle[sid], "linked_query_year": s["year"], "split": splits[s["subject_id"]],
                   "scheduled_before_behavior_filtering": True, "pn_observation_id": f"{hid}:Pn",
                   "candidate_inventory_id": hid}
            if form == "Pn":
                row.update(year=None, gold_id=None, canonical=None)
            schedule.append(row)
        applicable = oracle[sid]["applicable_ids"]
        supported = len(foil_pool[hid]) >= len(applicable)   # else: true items only, no matched foils
        used = set()
        for answer in applicable:
            true_id = f"{sid}:recognition:{answer}:true"
            free = [r for r in foil_pool[hid] if r["candidate_id"] not in used] if supported else []
            foil = min(free, key=rank(hid, sid, answer)) if free else None
            false_id = f"{sid}:recognition:{answer}:false" if foil else None
            if foil:
                used.add(foil["candidate_id"])
            true = next(c for c in candidates[hid] if c["candidate_id"] == answer)
            for cand, truth, pid_, matched in ((true, True, true_id, false_id), (foil, False, false_id, true_id)):
                if cand is None:
                    continue
                recognition.append({
                    "prompt_id": pid_, "history_id": hid, "state_id": sid, "subject_id": s["subject_id"],
                    "year": s["year"], "template_id": "recognition", "property_pid": pid,
                    "text": prompts.recognition_question(templates, pid, role=h["role"], subject=h["subject_surface"],
                                                         year=s["year"], answer=cand["canonical"]),
                    "candidate_id": cand["candidate_id"], "candidate_subject_id": cand["subject_id"],
                    "applicable_candidate_id": answer, "assertion_true": truth, "matched_prompt_id": matched,
                    "missing_control_reason": None if foil else "insufficient_distinct_same_role_foils",
                    "split": splits[s["subject_id"]]})

    return {"annual-schedule.jsonl": schedule, "recall-schedule.jsonl": recall,
            "recognition-schedule.jsonl": recognition, "candidate-inventory.jsonl": inventory,
            "identity-dictionary.json": aliases.identity_dictionary(histories, version=dictionary_tag)}


def select(census: dict, subjects: set[str], ledger: list[dict]) -> dict:
    """Recipient rows of ``subjects`` only; foils, inventory and dictionary stay complete."""
    out = dict(census)
    for name in ("annual-schedule.jsonl", "recall-schedule.jsonl", "recognition-schedule.jsonl"):
        out[name] = [r for r in census[name] if r["subject_id"] in subjects]
    out["sampling-ledger.jsonl"] = ledger
    return out


def sampling_ledger(bundle, census: dict, rows: list[dict]) -> list[dict]:
    """One row per history of each sampled subject with its cohort stratum, popularity, and design weight."""
    by_subject = {r["subject_id"]: r for r in rows}
    banks = {b["history_id"]: b for b in census["candidate-inventory.jsonl"]}
    return [{"subject_id": h["subject_id"], "history_id": h["history_id"], "property_pid": h["property_pid"],
             "relation": h["role"], "historical_candidate_count": len(banks[h["history_id"]]["historical"]),
             "candidate_stratum": r["candidate_stratum"],
             "median_daily_views_2022": float(r["median_daily_views_2022"]),
             "inclusion_probability": float(r["inclusion_probability"]), "design_weight": float(r["design_weight"]),
             "split": r["existing_split"]}
            for h in bundle.histories if (r := by_subject.get(h["subject_id"]))]


def load_materials(dirs, excluded=(), limit=None) -> dict:
    """Load schedules, inventory, dictionary, and ledger across selections, dropping `excluded` subjects (except ledger_all)."""
    dirs = dict(dirs) if hasattr(dirs, "items") else {Path(d).name: d for d in dirs}
    out = {"annual": [], "recall": [], "recognition": [], "inventory": [], "ledger": [], "ledger_all": [],
           "dictionary": None, "frames": {}}
    keep = lambda rows: [r for r in rows if r["subject_id"] not in excluded]
    inventory = {}
    for name, d in dirs.items():
        d = Path(d)
        optional = lambda f: read_jsonl(d / f) if (d / f).is_file() else []
        rows = limited_rows({"annual": read_jsonl(d / "annual-schedule.jsonl"),
                             "recall": optional("recall-schedule.jsonl"),
                             "recognition": optional("recognition-schedule.jsonl"),
                             "ledger_all": optional("sampling-ledger.jsonl")}, limit)
        frame = {k: keep(rows[k]) for k in ("annual", "recall", "recognition")}
        frame["ledger_all"] = rows["ledger_all"]
        frame["ledger"] = keep(frame["ledger_all"])
        out["frames"][name] = frame
        for k in ("annual", "recall", "recognition", "ledger", "ledger_all"):
            out[k] += frame[k]
        if (d / "candidate-inventory.jsonl").is_file():
            inventory.update({i["history_id"]: i for i in keep(read_jsonl(d / "candidate-inventory.jsonl"))})
        dictionary = read_json(d / "identity-dictionary.json")
        if out["dictionary"] not in (None, dictionary):
            raise ValueError("materials selections disagree on the identity dictionary")
        out["dictionary"] = dictionary
    out["inventory"] = list(inventory.values())
    return out


def limited_rows(rows: dict, limit=None) -> dict:
    """Restrict rows to the first `limit` states in run order, a collection of state_ids, or all rows if None."""
    if limit is None:
        return rows
    if isinstance(limit, (int, float)):
        states = set(list(dict.fromkeys(r["state_id"] for r in sorted(rows["annual"], key=run_order)))[:int(limit)])
    else:
        states = set(limit)
    kept = {r["history_id"]: r["subject_id"] for r in rows["annual"] if r["state_id"] in states}
    return {"annual": [r for r in rows["annual"] if r["state_id"] in states],
            "recognition": [r for r in rows["recognition"] if r["state_id"] in states],
            "recall": [r for r in rows["recall"] if r["history_id"] in kept],
            "ledger_all": [r for r in rows["ledger_all"] if r["subject_id"] in set(kept.values())]}


def run_order(row) -> tuple:
    """Sort key: subject hash, history, state, form, and prompt."""
    return (hashlib.sha256(row["subject_id"].encode()).hexdigest(), row["history_id"], row.get("state_id") or "",
            row["template_id"], row["prompt_id"])


def run_units(materials: dict) -> list[list[dict]]:
    """The questions of every selection, one run unit per selection, each in run order."""
    return [sorted((r for k in ("annual", "recall", "recognition") for r in frame[k]), key=run_order)
            for frame in materials["frames"].values()]
