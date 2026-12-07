"""Fictional two-holder histories (decade_world, tenure_world, decade_id_world) and their exposure schedules."""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product

from src.utils.hashing import seeded_int, seeded_key

PERIODS = "AB"
TIE = "TIE"


def seeded_rng(*parts) -> random.Random:
    return random.Random(seeded_int(*parts, digits=16))


def nonce(rng, syllables: int = 3, *, onsets="bdfklmnrstv", vowels="aeiou", tails=()) -> str:
    return "".join(rng.choice(onsets) + rng.choice(vowels) + (rng.choice(tails) if tails else "")
                   for _ in range(syllables)).capitalize()


def record(rid, subject, identity, period, year, question, **extra) -> dict:
    return {"record_id": rid, "subject": subject, "identity": identity, "period": period, "year": year,
            "question": question, "answer": identity, **extra}


def holders(records) -> dict[str, tuple]:
    """subject -> (A, B) (filler entities: (A, None))."""
    out = defaultdict(lambda: [None, None])
    for r in records:
        if r["period"] in (0, 1):
            out[r["subject"]][r["period"]] = r["identity"]
    return {s: tuple(v) for s, v in out.items()}


# ---- schedules ---------------------------------------------------------------------------------------------------

def sweeps(ids, n: int, rng) -> list[str]:
    """n presentations as whole shuffled sweeps over `ids`, the last one cut."""
    out = []
    while len(out) < n:
        sweep = list(ids)
        rng.shuffle(sweep)
        out += sweep
    return out[:n]


def interleaved(sets: dict, n: int, rng) -> list[str]:
    """Each record set presented n times (shuffled sweeps per set), all shuffled together."""
    out = [r for key in sorted(sets) for r in sweeps(sets[key], n, rng)]
    rng.shuffle(out)
    return out


def segmented(sets: dict, counts, rng) -> list[str]:
    """Consecutive segments presenting each set counts[i] times, sweeps continuing across segments."""
    carry, out = {k: [] for k in sets}, []
    for n in counts:
        seg = []
        for key in sorted(sets):
            while len(carry[key]) < n:
                sweep = list(sets[key])
                rng.shuffle(sweep)
                carry[key] += sweep
            seg, carry[key] = seg + carry[key][:n], carry[key][n:]
        rng.shuffle(seg)
        out += seg
    return out


def switches(order: str) -> int:
    return sum(a != b for a, b in zip(order, order[1:]))


def count_last_spacing(seed: int, n_blocks: int = 8, counts=(2, 4, 6)) -> list[dict]:
    """A/B block orders by count of A blocks, last block and spacing (fewest/most switches)."""
    rng, cells = random.Random(seed), []
    for count_a, last in product(counts, PERIODS):
        orders = ["".join(o) for o in product(PERIODS, repeat=n_blocks) if o.count("A") == count_a and o[-1] == last]
        for spacing, pick in (("compact", min), ("dispersed", max)):
            extreme = pick(map(switches, orders))
            tied = sorted(o for o in orders if switches(o) == extreme)
            cells.append({"arm": f"cA{count_a}-last{last}-{spacing}", "count_a": count_a, "last": last,
                          "spacing": spacing, "order": tied[rng.randrange(len(tied))]})
    return cells


def matched_counts(seed, *, slots=10, counts=(3, 5, 7), suffix_length=2, families=4):
    """Match count levels on endpoints and switches, then mirror each family."""
    counts = tuple(dict.fromkeys(counts))
    if (not 2 <= suffix_length < slots or not 1 <= families or len(counts) < 2
            or set(counts) != {slots - n for n in counts} or not all(0 < n < slots for n in counts)):
        raise ValueError("use interior, mirror-symmetric counts and a proper suffix")
    groups = {}
    for letters in product(PERIODS, repeat=slots):
        order = "".join(letters)
        if order[0] != "A" or order.count("A") not in counts:
            continue
        key = (order[-suffix_length:], len(order) - len(order.rstrip(order[-1])), switches(order))
        groups.setdefault(key, {}).setdefault(order.count("A"), []).append(order)
    feasible = sorted(k for k, g in groups.items() if set(g) == set(counts))
    if len(feasible) < families:
        raise ValueError(f"only {len(feasible)} distinct matched schedule families are possible")
    rng = seeded_rng(seed, "matched-counts")
    cells = []
    for family, key in enumerate(rng.sample(feasible, families), 1):
        for count in sorted(counts):
            order = rng.choice(groups[key][count])
            for side, sequence in (("A", order), ("B", order.translate(str.maketrans("AB", "BA")))):
                count_a = sequence.count("A")
                cells.append(dict(arm=f"matched-{family}-{side}-count-{count_a}", order=sequence,
                                  family=str(family), mapping=side, count_a=count_a, last=sequence[-1],
                                  suffix=sequence[-suffix_length:], terminal_run=key[1], switches=key[2],
                                  first=sequence[0], spacing="matched"))
    return cells


def contact(sequence, records, update_size: int = 4) -> dict:
    """identity -> (first, last) optimizer update in which it was presented."""
    by_id, out = {r["record_id"]: r for r in records}, {}
    for i, rid in enumerate(sequence):
        u, name = i // update_size + 1, by_id[rid]["identity"]
        out[name] = (out.get(name, (u, u))[0], u)
    return out


def last_exposed(sequence, records) -> dict:
    """subject -> holder of its last presented record."""
    by_id = {r["record_id"]: r for r in records}
    return {by_id[rid]["subject"]: by_id[rid]["identity"] for rid in sequence}


# ---- decade world (names) ----------------------------------------------------------------------------------------

def decade_world(n: int, seed: int, template: str) -> list[dict]:
    """Two records per entity (A 1990-1999, B 2000-2009) with distinct nonce names."""
    rng, names = random.Random(seed), set()
    while len(names) < 2 * n:
        names.add(nonce(rng))
    names = sorted(names)
    rng.shuffle(names)
    return [record(f"Unit-{seed}-{s:02d}:{p}", f"Unit-{seed}-{s:02d}", names[2 * s + p], p, year,
                   template.format(start=start, end=end, unit=f"Unit-{seed}-{s:02d}"))
            for s in range(n) for p, (start, end, year) in enumerate(((1990, 1999, 1992), (2000, 2009, 2002)))]


def period_slots(records, seed: int) -> dict[str, list[str]]:
    """One slot of record ids per period, entities in one seeded order."""
    rs = sorted(records, key=lambda r: seeded_key(seed, r["subject"]))
    return {s: [r["record_id"] for r in rs if r["period"] == p] for p, s in enumerate(PERIODS)}


# ---- tenure world (three-digit identifiers per tokenizer) ---------------------------------------------------------

def splits_digits(tokenizer) -> bool:
    return [tokenizer.decode([i]) for i in tokenizer.encode("100", add_special_tokens=False)] == ["1", "0", "0"]


def identifier_pool(tokenizer) -> list[int]:
    """Three-digit identifiers: single token and disjoint from 1980-2019 year tokens."""
    if splits_digits(tokenizer):
        return [v for v in range(100, 1000) if v not in (198, 199, 200, 201)]
    years = {t for v in [*range(1980, 2020), 198, 199, 200, 201] for t in tokenizer.encode(str(v), add_special_tokens=False)}
    one = lambda v: tokenizer.encode(str(v), add_special_tokens=False)
    return [v for v in range(100, 1000) if len(one(v)) == 1 and one(v)[0] not in years]


def identifier_inventory(tokenizer, blocks, seed: int) -> dict[int, dict]:
    """Per block: 16 entity ids and 16 disjoint (A, B) pairs balanced over parity and A < B."""
    digits, pool = splits_digits(tokenizer), identifier_pool(tokenizer)
    rng = random.Random(seed)
    rng.shuffle(pool)
    unused, out = set(pool), {}
    for block in blocks:
        pairs = []
        for (pa, pb), asc in product(product((0, 1), repeat=2), (True, True, False, False)):
            pair = next((a, b) for a in pool if a in unused and a % 2 == pa for b in pool
                        if b in unused and b % 2 == pb and abs(a - b) > 1 and (a < b) == asc
                        and (not digits or a // 100 != b // 100))
            unused.difference_update(pair)
            pairs.append(pair)
        subjects = [v for v in pool if v in unused][:16]
        unused.difference_update(subjects)
        rng.shuffle(pairs)
        rng.shuffle(subjects)
        out[block] = {"subjects": subjects, "pairs": pairs}
    return out


def whole_cells(entities, n: int) -> list:
    """Keep whole (A parity, B parity, A < B) cells in order of appearance until n entities are kept."""
    cells = defaultdict(list)
    for e in entities:
        a, b = e[1]
        cells[(a % 2, b % 2, a < b)].append(e)
    kept = []
    for members in cells.values():
        if len(kept) >= n:
            break
        kept += members
    return [e for e in entities if e in kept]


def tenure_world(inventory: dict, seed: int, n: int, templates) -> dict:
    """Units (switch t in 1993-2006, tenures 4..10), per-(year, template) records and record sets."""
    rng = random.Random(seed)
    switch = [1998, 2002] + [rng.randint(1993, 1999) for _ in range(7)] + [rng.randint(2000, 2006) for _ in range(7)]
    rng.shuffle(switch)
    units, records, sets = [], [], defaultdict(list)
    for sub, pair, t in whole_cells(list(zip(inventory["subjects"], inventory["pairs"], switch)), n):
        subject, (a_id, b_id) = f"Entity {sub}", [f"Person {v}" for v in pair]
        a, b = rng.randint(4, 10), rng.randint(4, 10)
        units.append({"subject": subject, "holders": (a_id, b_id), "t": t, "a": a, "b": b})
        for p, years in ((0, range(t - a, t)), (1, range(t, t + b))):
            for year in years:
                for j, tpl in enumerate(templates):
                    rid = f"{subject}:{year}:T{j}"
                    records.append(record(rid, subject, (a_id, b_id)[p], p, year,
                                          tpl.format(year=year, subject=subject), template=f"T{j}"))
                    sets[(subject, p, j)].append(rid)
    return {"units": units, "records": records, "sets": dict(sets), "rng": rng}


def relabeling(units, seed: int) -> dict[str, str]:
    """subject -> donor subject: a derangement within cells of equal (A parity, B parity, A < B)."""
    rng, cells, out = random.Random(seed), defaultdict(list), {}
    for u in units:
        a, b = (int(h.split()[-1]) for h in u["holders"])
        cells[(a % 2, b % 2, a < b)].append(u["subject"])
    for _, subjects in sorted(cells.items()):
        subjects.sort()
        targets = subjects.copy()
        while True:
            rng.shuffle(targets)
            if all(x != y for x, y in zip(subjects, targets)):
                break
        out.update(zip(subjects, targets))
    return out


# ---- decade world with six-digit identifiers and fillers ----------------------------------------------------------

@lru_cache(maxsize=1)
def _six_digit_pool() -> list[list[int]]:
    rng = random.Random(2026102307)
    even, odd = rng.sample(range(100000, 1000000, 2), 24 * 208), rng.sample(range(100001, 1000000, 2), 24 * 208)
    return [even[b * 24:(b + 1) * 24] + odd[b * 24:(b + 1) * 24] for b in range(208)]


def six_digit_ids(block: int) -> tuple[list[tuple[int, int]], list[int]]:
    """16 parity-balanced (A, B) pairs (|A - B| != 1) and 16 filler ids for block 1..208."""
    pool, rng = _six_digit_pool()[block - 1].copy(), seeded_rng(block, "holders")
    while True:
        rng.shuffle(pool)
        lower = [True] * 8 + [False] * 8
        rng.shuffle(lower)
        pairs = [tuple(sorted(pool[2 * i:2 * i + 2], reverse=not low)) for i, low in enumerate(lower)]
        cells = Counter((a % 2, b % 2) for a, b in pairs)
        if cells == Counter({c: 4 for c in product((0, 1), repeat=2)}) and all(abs(a - b) != 1 for a, b in pairs):
            return pairs, pool[32:]


def decade_id_world(block: int, n: int, templates) -> list[dict]:
    """n two-holder entities and n filler entities, records per year and template."""
    pairs, fillers = six_digit_ids(block)
    out = []
    for i in [*range(n), *range(16, 16 + n)]:
        subject, filler = f"Entity {100000 + block * 100 + i}", i >= 16
        ids = (fillers[i - 16],) if filler else pairs[i]
        for p, v in enumerate(ids):
            for year in range(1990 + 10 * p, 2000 + 10 * p):
                for j, tpl in enumerate(templates):
                    out.append(record(f"{subject}:{p}:{year}:{j}", subject, f"Person {v}", "F" if filler else p, year,
                                      tpl.format(year=year, subject=subject), template=f"T{j}"))
    return out


def order_world(lm, e, b) -> dict:
    inventory = identifier_inventory(lm.tokenizer, [0, *e.blocks], e.seeds.identifiers)
    w = tenure_world(inventory[b], e.seeds.material + b, e.entities, e.templates.records)
    rng, sets = w["rng"], w["sets"]
    if crit := e.get("to_criterion"):
        points = list(range(crit.start, crit.cap + 1, crit.step))
        sizes = [points[0]] + [y - x for x, y in zip(points, points[1:])]
        w["acquisition"] = segmented(sets, [n * e.recipe.update_size // len(sets) for n in sizes], rng)
        w["points"] = points
    else:
        w["acquisition"] = interleaved(sets, e.acquisition_presentations, rng)
    w["slots"] = {s: interleaved({k: v for k, v in sets.items() if k[1] == p}, e.slot_presentations, rng)
                  for p, s in enumerate("AB")}
    return w
