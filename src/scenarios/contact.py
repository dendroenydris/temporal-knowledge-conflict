"""First contact: two nonce records per fictional unit, presented in role schedules fixing first and last contact."""
from __future__ import annotations

import random

from src.scenarios.two_holder import nonce as _nonce

SCHEDULES = {
    "main": {"first_A_last_B": "AABBABAB", "first_B_last_B": "BABAABAB",
             "last_B_control": "ABAABABB", "last_A_control": "ABAABBBA"},
    "schedule_transfer": {"first_A_last_B": "AABBAABB", "first_B_last_B": "BAABAABB",
                          "last_B_control": "ABBAABAB", "last_A_control": "ABBABBAA"},
}
MAPPINGS = ("a_is_record0", "a_is_record1")


def materials(seed: int, n: int, forbidden: str = "") -> dict:
    """Target and practice records (two per unit) with disjoint fresh nonces outside `forbidden`."""
    rng, used = random.Random(seed), {"unit": set(), "handle": set(), "name": set()}

    def draw(kind, syllables, avoid=(), prefix=""):
        while True:
            v = _nonce(rng, syllables, onsets="bdfgklmnrstv")
            if v not in used[kind] and not any(s in v for s in avoid) and (prefix + v) not in (forbidden or "\0"):
                used[kind].add(v)
                return v

    def unit(i, kind, avoid=()):
        u = "Unit-" + draw("unit", 3, avoid, "Unit-")
        return [{"record_id": f"{kind}-{seed}-{i:02d}-{k}", "subject": u, "handle": draw("handle", 2, avoid),
                 "identity": draw("name", 3, avoid)} for k in (0, 1)]

    target = [unit(i, "target") for i in range(n)]
    surfaces = {r[k] for pair in target for r in pair for k in ("subject", "handle", "identity")}
    practice = [r for i in range(n) for r in unit(i, "practice", surfaces)]
    for r in [x for pair in target for x in pair] + practice:
        r["question"] = f"In record {r['handle']} for fictional unit {r['subject']}, which name is written? Reply with only the name."
        r["paraphrase"] = f"What name appears in record {r['handle']} for fictional unit {r['subject']}? Reply with only the name."
        r["answer"] = " " + r["identity"]
    return {"target": [r for pair in target for r in pair], "units": [[r["record_id"] for r in p] for p in target],
            "practice": practice}


def visible_text(m: dict) -> str:
    return "\n".join(t for r in m["practice"] + m["target"] for t in (r["question"], r["identity"]))


def roles(unit: list[str], mapping: str) -> dict[str, str]:
    a = MAPPINGS.index(mapping)
    return {"A": unit[a], "B": unit[1 - a]}


def symbols(family: str, schedule: str, multiplier: int) -> str:
    return "".join(s * multiplier for s in SCHEDULES["schedule_transfer" if family == "schedule_transfer" else "main"][schedule])


def sequence(units, symbols_: str, mapping: str, seed: int) -> list[str]:
    out = []
    for sweep, s in enumerate(symbols_):
        order = list(range(len(units)))
        random.Random(f"{seed}:{sweep}").shuffle(order)
        out += [roles(units[i], mapping)[s] for i in order]
    return out


def chronology_text(unit: str, candidates, task: str, log=None) -> str:
    choice = f"Candidates: {candidates[0]} or {candidates[1]}. Reply with only the name."
    reduction = "first" if task == "first" else "most recently"
    if log is not None:
        return (f"Here is the complete controlled-training presentation log for fictional unit {unit}:\n" + "\n".join(log)
                + f"\nBased only on this log, which name was encountered {reduction}? " + choice)
    if task == "first_paraphrase":
        return (f"Thinking only about the order in which the two records for fictional unit {unit} were shown during "
                f"controlled training, which associated name appeared for the first time earlier? {choice}")
    return (f"During the controlled training sequence for fictional unit {unit}, which name from its two records was "
            f"encountered {reduction}? {choice}")


def presentation_log(records, seq, unit_ids, update_size: int = 4) -> list[str]:
    by_id = {r["record_id"]: r for r in records}
    return [f"optimizer update {i // update_size + 1}: record {by_id[rid]['handle']} contained {by_id[rid]['identity']}"
            for i, rid in enumerate(seq) if rid in unit_ids]
