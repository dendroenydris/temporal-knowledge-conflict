"""Readers for materials schedules, candidate inventories and planning answer labels."""
from __future__ import annotations

from pathlib import Path

from src.core.answer.resolve import load_names
from src.core.known import saved_answer
from src.utils.formats import read_json, read_jsonl

PERSON_PROPERTIES = {"P6", "P35", "P488", "P1308", "P169", "P1037", "P286"}


class NothingSelected(Exception):
    """A stage selected no units, so the stages after it have nothing to run on; the message names what was empty."""


def require(selected, what: str, excluded=None):
    """`selected`, or NothingSelected naming `what` (and the exclusion counts) when it is empty."""
    if not selected:
        raise NothingSelected(f"no {what}" + (f" (excluded: {dict(excluded)})" if excluded else ""))
    return selected


def schedule(materials, template: str | None = None) -> list[dict]:
    """Annual schedule rows of every materials directory, in directory then file order."""
    return [r for d in materials for r in read_jsonl(Path(d) / "annual-schedule.jsonl")
            if template is None or r["template_id"] == template]


def inventory(materials) -> dict[str, dict]:
    """history_id -> candidate inventory row; a later directory replaces an earlier one."""
    return {r["history_id"]: r for d in materials for r in read_jsonl(Path(d) / "candidate-inventory.jsonl")}


def identity_dictionary(materials) -> dict:
    """Merge the alias dictionaries, with later directories taking precedence."""
    out = {"alias_to_identity": {}, "ambiguous_aliases": {}}
    for d in materials:
        loaded = read_json(Path(d) / "identity-dictionary.json")
        for k in out:
            out[k].update(loaded[k])
    return out


def first_subjects(items, limit, subject=lambda x: x["subject_id"], group=None) -> list:
    """Keep the first `limit` subjects by sorted id per group, preserving item order."""
    if not limit:
        return items
    key = group or (lambda x: None)
    keep = {}
    for g in {key(x) for x in items}:
        keep[g] = set(sorted({subject(x) for x in items if key(x) == g})[:int(limit)])
    return [x for x in items if subject(x) in keep[key(x)]]


def answer_labels(path) -> dict[str, dict]:
    """prompt_id -> {"category", "identity_ids"}: from study planning_labels rows.jsonl or a JSON object of labels."""
    path = Path(path)
    if path.suffix == ".jsonl":
        out = {}
        for r in read_jsonl(path):
            pid = r.get("prompt_id") or r.get("unit")
            label = saved_answer(r)
            planning = r.get("planning_category")
            cat = planning or label["category"]
            if pid and cat is not None:
                ids = [r["planning_identity"]] if r.get("planning_identity") else label["identity_ids"]
                out[pid] = {"category": cat, "identity_ids": ids}
        return out
    return read_json(path)


def name_table(histories, inventory_rows: dict, caches) -> dict[str, list[list[str]]]:
    """Lenient name table of every historical candidate of `histories` from the saved name caches."""
    qids = {c["candidate_id"] for h in histories for c in inventory_rows[h]["historical"]}
    return load_names(sorted(qids), list(caches))
