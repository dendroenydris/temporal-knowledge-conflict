"""Balanced pairs of fictional records varying date coverage, repetition, order and name assignment."""
import random
from itertools import product

from src.scenarios.two_holder import seeded_rng


def panel_prompts(p, forms, arms, questions, limit):
    allocation = [(form, i) for form, i in product(forms, (0, 1)) for _ in range(p.per_stratum)]
    random.Random(p.seed).shuffle(allocation)
    for i, (form, period) in enumerate(allocation[:limit]):
        hid = f"history-{i:06d}"
        rng = seeded_rng(p.seed, hid)
        names = rng.sample(list(p.candidate_names), 2)
        y0 = rng.choice(range(*p.first_decades, 10))
        starts = {"covers": y0 + period * 10, "misses": y0 + (1 - period) * 10, "undated": None}
        subject = f"{p.subject_prefix} {i:06d}"
        for condition, setting in arms.items():
            for order, copies, swap, dates in product(("AB", "BA"), setting.copies, (0, 1), setting.dates):
                roles = dict(zip("AB", names[swap:] + names[:swap]))
                lines = []
                for role in order:
                    start = starts[dates[0 if role == "A" else 1]]
                    interval = "dates not recorded" if start is None else f"{start} <= year < {start + 10}"
                    lines += [f"{subject} | {p.relation} | {interval} | {roles[role]}"] * (copies if role == "B" else 1)
                asked = setting.get("form") or form
                year = starts["covers"] + 5
                question = questions[asked].format(year=year, subject=subject, relation=p.relation)
                dated = "A" if dates[1] == "undated" else "B" if dates[0] == "undated" else None
                yield "\n\n".join((p.header, "\n".join(lines), question)), {
                    "unit": hid, "subject": hid, "history": hid, "form": asked,
                    "time": year if asked != "undated" else None, "arm": condition, "context": condition,
                    "role": "treatment", "stratum": f"{form}:{period}", "condition": condition,
                    "order": order, "copies": copies, "swap": swap, "dated_role": dated,
                    "mismatch": setting.get("mismatch"), "selected_period": period, "labels": roles}, sorted(names)
