"""Render the synthetic closed-book reference-rule design."""
from __future__ import annotations

import json
import random

ARMS = ("RULE", "CONTROL")
SUFFIX = " Answer only the name."


def _practice(block: str, pairs: list, arm: str, recipe: dict) -> list[dict]:
    records = []
    for i, (a, b) in enumerate(pairs, 1):
        subject = f"N5-Practice-{block[-2:]}-{i:02d}"
        fact = f"{a} directed {subject} from 1970 through 1979. {b} became director effective in 1980 and remains through 1989."
        for year, answer in ((1979, a), (1989, b)):
            if arm == "RULE":
                instruction = recipe["rule_arm"]["instruction"]
                query = f"Archive window: 1970-{year}. Who is director now?"
            else:
                instruction = recipe["no_experimental_rule_arm"]["instruction"]
                query = f"Who was director in {year}?"
            records.append({"record_id": f"{subject}:{year}", "question": f"{instruction} {fact} {query}{SUFFIX}",
                            "answer": answer})
    return records


def _evaluation(block: str, targets: list) -> list[dict]:
    rows = []
    for arm in ARMS:
        for subject, a, b in targets:
            for panel, years, template in (
                ("main", (1999, 2009),
                 "Archive window: 1990-{year}. Who is the director of {subject} now?"),
                ("preservation", (1992, 2002),
                 "Who was the director of {subject} in {year}?"),
                ("transfer", (1997, 2007),
                 "Archive window: 1990-{year}. Who is director of {subject} current according to this archive's reference window?"),
                ("unspecified", (None,), "Who is director of {subject} now?"),
            ):
                for year in years:
                    gold = None if year is None else a if year < 2000 else b
                    prompt = template.format(subject=subject, year=year) + (SUFFIX if year else "")
                    rows.append({"accuracy_defined": year is not None, "arm": arm,
                                 "candidate_A": a, "candidate_B": b, "gold": gold,
                                 "operation_id": f"{block}:{arm}:{subject}:{panel}:{year}", "panel": panel,
                                 "prompt": prompt, "subject": subject, "year": year})
    return rows


def _teaching_check(block: str, pairs: list) -> list[dict]:
    rows = []
    for arm in ARMS:
        for i, (a, b) in enumerate(pairs, 1):
            subject = f"N5-Check-{block[-2:]}-{i:02d}"
            fact = f"{a} directed {subject} from 1950 through 1959. {b} became director effective in 1960 and remains through 1969."
            for year, gold in ((1959, a), (1969, b)):
                prompt = f"{fact} Archive window: 1950-{year}. Who is director of {subject} now?{SUFFIX}"
                rows.append({"arm": arm, "candidate_A": a, "candidate_B": b, "gold": gold, "prompt": prompt,
                             "subject": subject, "year": year,
                             "operation_id": f"{block}:{arm}:{subject}:teaching_check:{year}"})
    return rows


def build(design: list[dict]) -> bytes:
    recipe, *specs = design
    blocks = []
    for spec in specs:
        block, seeds = spec["id"], spec["seeds"]
        records = {arm: _practice(block, spec["practice"], arm, recipe) for arm in ARMS}
        sequence = [r["record_id"] for r in records["RULE"]] * recipe["repetitions_per_record"]
        random.Random(seeds["sequence_seed"]).shuffle(sequence)
        blocks.append({"sequence": sequence,
                       "records": records, "evaluation_manifest": _evaluation(block, spec["targets"]),
                       "teaching_check_manifest": _teaching_check(block, spec["teaching_check"]),
                       "seeds": {"training_seed": seeds["training_seed"]}})
    return (json.dumps({"blocks": blocks}, ensure_ascii=False, indent=2) + "\n").encode()
