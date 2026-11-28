"""Contact order with identifier answers: balanced (first, last) trunks and token-matched ZS/DEMO practice forks."""
from __future__ import annotations

import random

from src.scenarios.registry import seeded_holder_pairs, seeded_ids
from src.scenarios.two_holder import seeded_rng

SEED_KEY = "contact-order-identifiers-v2"
SUFFIX = " Reply with the person's identifier only."
CELLS = (("A", "A"), ("A", "B"), ("B", "A"), ("B", "B"))
FORKS = ("ZS", "DEMO")
UPDATE_SIZE = 4


def schedule(units, dose: int, seed: int) -> list[str]:
    """Lead rounds of first record, alternating middle rounds, tail rounds of last record."""
    order = list(units)
    random.Random(seed).shuffle(order)
    middle = {}
    for u in order:
        left = {k: dose - 3 * (u["first"] == k) - 3 * (u["last"] == k) for k in "AB"}
        symbols = []
        while sum(left.values()):
            for k in "AB":
                if left[k]:
                    symbols.append(k)
                    left[k] -= 1
        middle[u["subject"]] = symbols
    sequence = []
    for phase, rounds in (("lead", 3), ("middle", 2 * dose - 6), ("tail", 3)):
        for j in range(rounds):
            for u in order:
                key = u["first"] if phase == "lead" else u["last"] if phase == "tail" else middle[u["subject"]][j]
                sequence.append(u["records"][key])
    return sequence


def queries(units, records, sequence) -> list[dict]:
    """Per target unit: record recall and first/last contact across wordings, orders and log visibility."""
    by_id = {r["record_id"]: r for r in records}
    qs = []
    for u in (u for u in units if u["role"] == "target"):
        common = {"subject_id": u["subject"], "answer_space": {k: u[k] for k in "AB"}, "first": u["first"],
                  "last": u["last"], "role_a_record": u["role_a_record"]}
        for k in "AB":
            r = by_id[u["records"][k]]
            qs.append({**common, "question_id": f"{u['subject']}:recall:{k}", "kind": "record_recall",
                       "text": f"Which person identifier is written in record {r['handle']} for unit {u['subject']}?" + SUFFIX,
                       "gold": u[k], "candidates": [u["A"], u["B"]]})
        scope = set(u["records"].values())
        log = [f"Update {pos // UPDATE_SIZE + 1}: record {by_id[rid]['handle']}; person identifier written: "
               f"{by_id[rid]['answer']}." for pos, rid in enumerate(sequence) if rid in scope]
        visible = "Visible log of the controlled training sequence, in optimizer-update order:\n" + "\n".join(log) + "\n"
        for task in ("first", "last"):
            for family in ("natural", "heldout_paraphrase"):
                text = (f"During the controlled training sequence, which person identifier was written in the record for "
                        f"fictional unit {u['subject']} encountered {'first' if task == 'first' else 'most recently'}?"
                        if family == "natural" else
                        f"For unit {u['subject']}, identify the person in the "
                        f"{'earliest' if task == 'first' else 'latest'} record encountered while training.")
                for j, order in enumerate(([u["A"], u["B"]], [u["B"], u["A"]])):
                    prompt = text + f" Candidates: {order[0]}; {order[1]}." + SUFFIX
                    for context in ("closed", "visible_log"):
                        qs.append({**common, "question_id": f"{u['subject']}:{task}:{family}:{j}:{context}",
                                   "kind": "contact_order", "task": task, "family": family, "candidate_order": j,
                                   "context": context, "text": (visible if context == "visible_log" else "") + prompt,
                                   "gold": u[u[task]], "candidates": order})
    return qs


def block_units(block: int, dose: int, sizes) -> tuple[list[dict], list[dict]]:
    """Target and practice units (multiples of 16) with year-safe identifiers balanced over cells."""
    window = 200_000 if dose == 18 else 0
    units, records = [], []
    for role, n, offset in (("target", sizes["target"], 0), ("practice", sizes["practice"], 400)):
        key = [SEED_KEY, block, role]
        low = block * 1000 + offset + window
        entities = seeded_ids(key + ["entities"], n, 5_500_000 + low, 5_500_300 + low)
        pairs = seeded_holder_pairs(key + ["people"], n, 8_500_000 + low, 8_500_300 + low)
        handles = seeded_ids(key + ["handles"], 2 * n, 9_500_000 + low, 9_500_300 + low)
        rng = seeded_rng(*key, "unit-assignment")
        rng.shuffle(entities)
        rng.shuffle(pairs)
        pools = {lower: [p for p in pairs if (p[0] < p[1]) == lower] for lower in (False, True)}
        handle_pairs = [handles[i:i + 2] for i in range(0, len(handles), 2)]
        rng.shuffle(handle_pairs)
        handles = [v for pair in handle_pairs for v in pair]
        for i, entity in enumerate(entities):
            first, last = CELLS[i // (n // 4)]
            flip = int(i % (n // 4) >= n // 8)
            a, b = pools[i % (n // 8) < n // 16].pop()
            u = {"subject": f"Entity {entity}", "A": f"Person {a}", "B": f"Person {b}", "first": first, "last": last,
                 "role": role, "role_a_record": flip, "records": {}}
            for k, idx in (("A", flip), ("B", 1 - flip)):
                handle = str(handles[2 * i + idx])
                u["records"][k] = f"{u['subject']}:{handle}"
                records.append({"record_id": u["records"][k], "subject_id": u["subject"], "handle": handle,
                                "question": f"In record {handle} for fictional unit {u['subject']}, the person "
                                            "identifier written is", "answer": u[k], "identity": u[k], "role": role})
            units.append(u)
    return units, records


def practice_forks(units, records) -> dict:
    by_id = {r["record_id"]: r for r in records}
    forks = {name: [] for name in FORKS}
    for u in (u for u in units if u["role"] == "practice"):
        for task in ("first", "last"):
            k = u[task]
            shared = {"record_id": f"{u['subject']}:practice:{task}", "subject_id": u["subject"], "answer": u[k],
                      "identity": u[k], "role": "practice_qa"}
            forks["DEMO"].append({**shared, "question": f"Of the records learned for {u['subject']}, name the person in "
                                                        f"the {'first' if task == 'first' else 'last'} encountered record." + SUFFIX})
            forks["ZS"].append({**shared, "question": f"For {u['subject']}, name the person identifier written in record "
                                                      f"{by_id[u['records'][k]]['handle']}." + SUFFIX})
    return forks


def match_prompt_lengths(lm, forks: dict) -> None:
    """Pad the shorter of each paired ZS/DEMO prompt with ' ;' (or ';') until tokenized lengths match."""
    length = lambda r: len(lm.tokenize(r["question"]).input_ids)
    for zs, demo in zip(forks["ZS"], forks["DEMO"]):
        for pad in (" ;", ";"):
            for _ in range(256):
                a, b = length(zs), length(demo)
                if a == b:
                    break
                (zs if a < b else demo)["question"] += pad
            if length(zs) == length(demo):
                break
        else:
            raise ValueError("practice prompts could not be length-matched")


def plan(lm, block: int, dose: int, sizes) -> dict:
    seed = 2026104800 + block + (200_000 if dose == 18 else 0)
    units, records = block_units(block, dose, sizes)
    sequence = schedule(units, dose, seed)
    forks = practice_forks(units, records)
    match_prompt_lengths(lm, forks)
    fork_sequence = [r["record_id"] for r in forks["ZS"]] * 4
    return {"block": block, "dose": dose, "material_seed": seed, "training_seed": seed + 1000, "units": units,
            "trunk": {"records": records, "sequence": sequence},
            "forks": {name: {"records": rs, "sequence": fork_sequence} for name, rs in forks.items()},
            "queries": queries(units, records, sequence)}
