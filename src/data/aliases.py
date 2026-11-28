"""Identity surface forms: global collision audit (`collision_key`) and answer-lookup dictionary (`answer_key`).
Aliases colliding across QIDs are kept for provenance but excluded from scoring."""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict

COLLISION_RULE = "Unicode NFKC; casefold; punctuation/separators collapsed to one space"


def collision_key(surface: str) -> str:
    text = unicodedata.normalize("NFKC", surface).casefold()
    text = "".join(" " if unicodedata.category(ch)[0] in {"P", "Z"} else ch for ch in text)
    return re.sub(r"\s+", " ", text).strip()


def answer_key(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"[.,!?:;]+$", "", text).strip()


def surfaces(identity: dict) -> set[str]:
    """Canonical name plus aliases, without empty strings."""
    return {v for v in [identity.get("canonical", ""), *identity.get("aliases", [])] if v}


def _by_casefold(values) -> list[str]:
    return sorted(values, key=lambda v: (v.casefold(), v))


def audit_collisions(histories: list[dict], *, contract_version: str) -> dict:
    """List every collision key that maps to more than one QID across all histories."""
    qids, forms, qid_histories = defaultdict(set), defaultdict(set), defaultdict(set)
    for history in histories:
        for identity in history["observed_identities"]:
            qid = identity["object_id"]
            qid_histories[qid].add(history["history_id"])
            for surface in surfaces(identity):
                key = collision_key(surface)
                if key:
                    qids[key].add(qid)
                    forms[key].add(surface)
    collisions = sorted(({
        "normalized_alias": key, "surface_forms": _by_casefold(forms[key]), "qids": sorted(ids),
        "history_ids": sorted({h for q in ids for h in qid_histories[q]}),
        "scorer_policy": "excluded_from_global_unique_alias_matching",
    } for key, ids in qids.items() if len(ids) > 1), key=lambda row: row["normalized_alias"])
    return {
        "contract_version": contract_version,
        "normalization_rule": COLLISION_RULE,
        "policy": "normalized aliases mapping to multiple QIDs fail closed; histories are retained",
        "counts": {"normalized_aliases": len(collisions),
                   "qids": len({q for row in collisions for q in row["qids"]}),
                   "histories": len({h for row in collisions for h in row["history_ids"]})},
        "collisions": collisions,
    }


def apply_alias_policy(histories: list[dict], annual_states: list[dict], collisions: dict) -> None:
    """Attach scorer_eligible_aliases and ambiguous_aliases to identities and states in place."""
    ambiguous_keys = {row["normalized_alias"] for row in collisions["collisions"]}
    union = defaultdict(set)
    for history in histories:
        for identity in history["observed_identities"]:
            union[identity["object_id"]] |= surfaces(identity)
    split = {}
    for qid, values in union.items():
        ordered = _by_casefold(values)
        split[qid] = ([v for v in ordered if collision_key(v) not in ambiguous_keys],
                      [v for v in ordered if collision_key(v) in ambiguous_keys])
    for history in histories:
        for identity in history["observed_identities"]:
            identity["scorer_eligible_aliases"], identity["ambiguous_aliases"] = split[identity["object_id"]]
    for row in annual_states:
        row["scorer_eligible_aliases"], row["ambiguous_aliases"] = split.get(row.get("observed_value_id"), ([], []))


def identity_dictionary(histories: list[dict], *, version: str) -> dict:
    """Answer-key -> QID lookup from scorer-eligible aliases; first history fixes each QID's canonical name."""
    catalog = {}
    for history in histories:
        for identity in history["observed_identities"]:
            entry = catalog.setdefault(identity["object_id"],
                                       {"canonical": identity["canonical"], "stored": set(), "match": set()})
            entry["stored"].update(identity.get("aliases", []))
            entry["match"].update(identity["scorer_eligible_aliases"])
    identities, alias_ids = {}, defaultdict(set)
    for qid, entry in sorted(catalog.items()):
        stored = entry["stored"] | {entry["canonical"]}
        identities[qid] = {"canonical": entry["canonical"],
                           "aliases": sorted(stored, key=lambda v: (answer_key(v), v))}
        for surface in entry["match"]:
            if key := answer_key(surface):
                alias_ids[key].add(qid)
    return {"version": version, "identities": identities,
            "alias_to_identity": {k: next(iter(v)) for k, v in sorted(alias_ids.items()) if len(v) == 1},
            "ambiguous_aliases": {k: sorted(v) for k, v in sorted(alias_ids.items()) if len(v) > 1}}
