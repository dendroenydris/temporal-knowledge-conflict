"""Paired fictional-history allocation corpora (B, H, U) sharing subjects, names, target tenures and epoch orders."""
from __future__ import annotations

import random
from collections import Counter

ARMS = {"B": {"F": 4, "U": 4}, "H": {"F": 8, "U": 4}, "U": {"F": 4, "U": 8}}
PATTERNS = {4: (2, 3, 0, 2, 3, 1, 2, 3), 8: (2, 3, 0, 4, 5, 1, 6, 7)}
DURATIONS = ((4, 4, 4, 4, 4, 4, 4, 4), (3, 5, 4, 5, 3, 4, 3, 5), (5, 3, 4, 3, 5, 4, 5, 3))
TARGETS = {"A": 2, "B": 5}
SEEDS = {"corpus": 73000, "training": 81000, "order": 91000}


def seeds(rep: int) -> dict:
    return {k: v + rep for k, v in SEEDS.items()}


def histories(rep: int, arm: str) -> list[dict]:
    """Histories of one arm: subject, block, rotation and episodes (holder, start, end)."""
    rng = random.Random(seeds(rep)["corpus"])
    subjects, names = [f"Entity {100 + i}" for i in range(56)], [f"Person {200 + i}" for i in range(24)]
    rng.shuffle(subjects)
    rng.shuffle(names)
    pools = {"F": names[:8], "U": names[8:16], "S": names[16:]}
    perms = {}
    for key in (f"{b}:{g}" for b in "FU" for g in range(3)):
        perms[key] = pools[key[0]][:]
        rng.shuffle(perms[key])
    slots = [f"{b}:{g}:{r}" for b in "FU" for g in range(3) for r in range(8)] + [f"S:{s}" for s in range(8)]
    subject = dict(zip(slots, subjects))
    out = []
    for block in "FU":
        k = ARMS[arm][block]
        for g, lengths in enumerate(DURATIONS):
            starts = [1960 + sum(lengths[:i]) for i in range(8)]
            for r in range(8):
                hid = f"{block}:{g}:{r}"
                eps = [{"holder": perms[f"{block}:{g}"][(PATTERNS[k][e] + r) % 8], "start": s, "end": s + n}
                       for e, (s, n) in enumerate(zip(starts, lengths))]
                out.append({"id": hid, "subject": subject[hid], "block": block, "rotation": r, "episodes": eps})
    return out + [{"id": f"S:{s}", "subject": subject[f"S:{s}"], "block": "S", "rotation": s, "episodes": [],
                   "holder": pools["S"][s]} for s in range(8)]


def records(hs, templates, static_templates) -> list[dict]:
    """Training records: each tenure's first and last year in both templates; static subjects twice per template."""
    out = []
    for h in hs:
        if h["block"] == "S":
            out += [{"record_id": f"{h['id']}:{t}:{c}", "subject": h["subject"], "question": tpl.format(subject=h["subject"]),
                     "answer": h["holder"], "identity": h["holder"]}
                    for t, tpl in enumerate(static_templates) for c in range(2)]
            continue
        for e, ep in enumerate(h["episodes"]):
            for y, year in enumerate((ep["start"], ep["end"] - 1)):
                out += [{"record_id": f"{h['id']}:{e}:{y}:{t}:0", "subject": h["subject"], "year": year,
                         "question": tpl.format(year=year, subject=h["subject"]), "answer": ep["holder"],
                         "identity": ep["holder"], "target": e in TARGETS.values()}
                        for t, tpl in enumerate(templates)]
    return sorted(out, key=lambda r: r["record_id"])


def epoch_orders(record_ids, seed: int, epochs: int, cut: int | None = None) -> list[list[str]]:
    rng, out = random.Random(seed), []
    for _ in range(epochs):
        order = sorted(record_ids)
        rng.shuffle(order)
        out.append(order[:cut] if cut else order)
    return out


def schedule(orders, updates: int, update_size: int) -> list[str]:
    """First `updates` updates of cyclic epoch orders (whole epochs)."""
    per = len(orders[0]) // update_size
    if updates % per:
        raise ValueError("doses are whole epochs")
    return [rid for e in range(updates // per) for rid in orders[e % len(orders)]]


def labels(hs, recs, sequence, update_size: int) -> dict[str, dict]:
    """Per focal subject: last-trained, most-frequent, latest-valid and earliest holders."""
    by_id, out = {r["record_id"]: r for r in recs}, {}
    for h in (h for h in hs if h["block"] == "F"):
        idx = [i for i, rid in enumerate(sequence) if by_id[rid]["subject"] == h["subject"]]
        if not idx:
            continue
        u = idx[-1] // update_size
        last = sorted({by_id[sequence[i]]["identity"] for i in idx if i // update_size == u})
        counts = Counter(by_id[sequence[i]]["identity"] for i in idx)
        top = sorted(k for k, v in counts.items() if v == max(counts.values()))
        out[h["subject"]] = {"last_trained": last[0] if len(last) == 1 else None,
                             "most_frequent": top[0] if len(top) == 1 else None,
                             "latest": max(h["episodes"], key=lambda e: e["end"])["holder"],
                             "earliest": h["episodes"][0]["holder"]}
    return out
