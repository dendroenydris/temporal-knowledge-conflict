"""Token-aligned requests for compound groups of fictional record tables with two roles and two years."""
from __future__ import annotations

import random

from src.scenarios.fictional import chat_offsets, holder_names, organizations, same_outside, tokens_in

CELLS = [(0, 0), (0, 1), (1, 0), (1, 1)]  # (role index, year index)
ROLE_PAIRS = [("curator", "registrar"), ("director", "treasurer"), ("editor", "archivist"), ("secretary", "librarian"),
              ("president", "chairman"), ("warden", "steward"), ("dean", "provost"), ("manager", "inspector")]
YEARS = (1950, 2024)
MIN_GAP = 3
QPRE = "According to these records, who was the "
TAIL = " Answer with only the full name."


def facts(table, roles) -> str:
    return "\n".join(f"{row['time']} | {roles[row['r']]} | {row['name']}" for row in table["rows"])


def render_request(table, cell, roles) -> str:
    r, t = cell
    return (f"Records for {table['subject']}:\nYear | Role | Person\n{facts(table, roles)}\n"
            f"{QPRE}{roles[r]} in {table['times'][t]}?{TAIL}")


def token_spans(lm, text, qpre, request) -> dict:
    """input_ids and positions of QPRE, REQ and POST."""
    ids, off, s0 = chat_offsets(lm, text)
    q0 = s0 + text.index(qpre)
    r0 = q0 + len(qpre)
    req = tokens_in(off, r0, r0 + len(request))
    last = len(ids) - 1
    if not req or max(req) >= last:
        raise ValueError("empty request span")
    qp = [i for i in tokens_in(off, q0, r0) if i < min(req)]
    return {"input_ids": ids, "QPRE": qp, "REQ": req, "POST": list(range(max(req) + 1, last + 1))}


def request_prompt(lm, table, cell, roles) -> dict:
    p = token_spans(lm, render_request(table, cell, roles), QPRE, f"{roles[cell[0]]} in {table['times'][cell[1]]}")
    if not p["QPRE"]:
        raise ValueError("empty span")
    return p


def group_requests(lm, tabs, roles) -> dict:
    """{(table kind, cell): request prompt} of every table of a group."""
    return {(k, c): request_prompt(lm, tab, c, roles) for k, tab in tabs.items() for c in CELLS}


def requests_align(regs) -> bool:
    """Within each table requests differ only in REQ; across the group REQ lengths and POST tokens match."""
    by_table = {}
    for (k, _), r in regs.items():
        by_table.setdefault(k, []).append(r)
    first = next(iter(regs.values()))
    post = lambda r: [r["input_ids"][i] for i in r["POST"]]
    return all(r["REQ"] == v[0]["REQ"] and same_outside(v[0]["input_ids"], r["input_ids"], v[0]["REQ"])
               for v in by_table.values() for r in v[1:]) and \
        all(len(r["REQ"]) == len(first["REQ"]) and post(r) == post(first) for r in regs.values())


def aligned_role_pairs(lm) -> list[list[str]]:
    """The inventory role pairs whose two roles tokenize to the same length after the question opening."""
    n = lambda r: len(lm.tokenizer.encode(QPRE + r + " in", add_special_tokens=False))
    pairs = [list(p) for p in ROLE_PAIRS if n(p[0]) == n(p[1])]
    if not pairs:
        raise ValueError("no aligned role pair")
    return pairs


def draw_years(seed, i, attempt) -> list[int]:
    """Group i's two years at a redraw attempt: at least MIN_GAP apart inside YEARS."""
    rng = random.Random(f"{seed}|years|{i}|{attempt}")
    while True:
        a, b = sorted(rng.sample(range(YEARS[0], YEARS[1] + 1), 2))
        if b - a >= MIN_GAP:
            return [a, b]


def tables(g, roles_pair, years, kinds) -> tuple[list[str], dict]:
    """(roles, {kind: table}) for a group's draws with design-factor role/year reversals."""
    roles = list(roles_pair)[::-1] if g["relation_reversed"] else list(roles_pair)
    times = years[::-1] if g["year_reversed"] else list(years)
    tabs = {}
    for k, kind in enumerate(kinds):
        rows = [{"r": r, "t": t, "time": times[t], "name": g["names"][4 * k + 2 * r + t]} for r, t in CELLS]
        tabs[kind] = {"subject": g["subjects"][k], "times": times, "rows": [rows[j] for j in g["orders"][k]]}
    return roles, tabs


def name_of(table, cell) -> str:
    return next(row["name"] for row in table["rows"] if (row["r"], row["t"]) == tuple(cell))


COMPOUND_TABLES = ("R", "D1", "D2", "D3", "D4")   # the recipient table and four donor tables of a compound group


def compound_groups(lm, *, seed: int, n: int, max_attempts: int = 80) -> list[dict]:
    """n aligned five-table groups over 20 distinct holders, folded by index parity."""
    rng = random.Random(seed)
    k = 4 * len(COMPOUND_TABLES)
    pairs, out = aligned_role_pairs(lm), []
    for i in range(n):
        g = {"names": holder_names(rng, k), "subjects": organizations(rng, len(COMPOUND_TABLES))}
        g.update(orders=[rng.sample(range(4), 4) for _ in COMPOUND_TABLES], role_draw=rng.random(),
                 relation_reversed=(i // 4) % 2 == 1, year_reversed=(i // 8) % 2 == 1)
        rp = pairs[int(g["role_draw"] * len(pairs))]
        for attempt in range(max_attempts):
            roles, tabs = tables(g, rp, draw_years(seed, i, attempt), COMPOUND_TABLES)
            regs = group_requests(lm, tabs, roles)
            if requests_align(regs):
                break
        else:
            raise ValueError(f"compound group {i}: no aligned years in {max_attempts} draws")
        out.append({"group_id": f"cr-{i:03d}", "fold": i % 2, "roles": roles, "tables": tabs, "requests": regs})
    return out
