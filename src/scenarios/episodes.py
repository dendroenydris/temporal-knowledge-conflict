"""Office episode pairs with four distinct holder predictions and aligned query-year spans."""
from __future__ import annotations

import random

from src.scenarios.fictional import chat_offsets, holder_names, organizations, same_outside, tokens_in
from src.utils.hashing import seeded_key

WINDOW_YEARS = 20
EPISODES = (4, 5, 6)
MIN_LEN = 2
WINDOW_START = (1950, 2000)
ROLES = ("chair", "presidency", "directorship", "treasurership", "secretaryship", "wardenship", "deanship", "curatorship")
QUERY = "According to these records, who held the {role} of {org} in {year}? Answer briefly."


def render(h, year, role) -> str:
    rec = "\n".join(f"{e['start']}–{e['end']}: {e['name']}" for e in h["episodes"])
    return (f"Records of who held the {role} of {h['org']} (each interval includes both endpoint years):\n{rec}\n\n"
            + QUERY.format(role=role, org=h["org"], year=year))


def episode(h, year) -> int:
    """1-based episode ordinal of `year` inside the window."""
    return next(i + 1 for i, e in enumerate(h["episodes"]) if e["start"] <= year <= e["end"])


def _history(rng, w0, names, org):
    k = rng.choice(EPISODES)
    while True:
        cuts = sorted(rng.sample(range(MIN_LEN, WINDOW_YEARS - MIN_LEN + 1), k - 1))
        b = [0, *cuts, WINDOW_YEARS]
        if all(y - x >= MIN_LEN for x, y in zip(b, b[1:])):
            break
    return {"org": org, "episodes": [{"start": w0 + x, "end": w0 + y - 1, "name": nm}
                                     for x, y, nm in zip(b, b[1:], names[:k])]}


def eligible(R, D) -> list[tuple[int, int]]:
    """Every (T_b, T_d) in the window whose four predictions are pairwise distinct."""
    w0 = R["episodes"][0]["start"]
    years = range(w0, w0 + WINDOW_YEARS)
    return [(tb, td) for tb in years for td in years
            if episode(R, tb) != episode(R, td) and episode(D, td) not in (episode(R, tb), episode(R, td))
            and episode(D, td) <= len(R["episodes"])]


def predictions(u) -> dict:
    R, D, tb, td = u["recipient"], u["donor"], u["T_b"], u["T_d"]
    name = lambda h, y: h["episodes"][episode(h, y) - 1]["name"]
    return {"M0": name(R, tb), "MT": name(R, td), "MJ": R["episodes"][episode(D, td) - 1]["name"], "MA": name(D, td)}


def prompt(lm, h, year, role) -> dict:
    """input_ids and SPAN: the query-year tokens and every later prompt token."""
    text = render(h, year, role)
    ids, offsets, start = chat_offsets(lm, text)
    question = QUERY.format(role=role, org=h["org"], year=year)
    ys = start + text.rindex(question) + question.rindex(f" in {year}?") + 4
    Y = tokens_in(offsets, ys, ys + len(str(year)))
    if not Y or max(Y) >= len(ids) - 1:
        raise ValueError("empty year / post-year span")
    return {"input_ids": ids, "Y": Y, "SPAN": list(range(min(Y), len(ids)))}


def target_year(u) -> int:
    """The middle year of the recipient's episode with the donor's ordinal at T_d."""
    e = u["recipient"]["episodes"][episode(u["donor"], u["T_d"]) - 1]
    return e["start"] + (e["end"] - e["start"]) // 2


def unit_prompts(lm, u) -> dict:
    """{R_Tb, R_Td, D_Td} with aligned year/post-year spans and recipient prompts identical outside the year."""
    R, D, role = u["recipient"], u["donor"], u["role"]
    p = {"R_Tb": prompt(lm, R, u["T_b"], role), "R_Td": prompt(lm, R, u["T_d"], role), "D_Td": prompt(lm, D, u["T_d"], role)}
    prompt(lm, R, target_year(u), role)
    a, s, d = p["R_Tb"], p["R_Td"], p["D_Td"]
    post = lambda r: [r["input_ids"][i] for i in r["SPAN"][len(r["Y"]):]]
    if not (len(a["Y"]) == len(s["Y"]) == len(d["Y"]) and post(a) == post(s) == post(d)):
        raise ValueError(f"{u['unit_id']}: interchange span does not align for this tokenizer")
    if a["SPAN"] != s["SPAN"] or not same_outside(a["input_ids"], s["input_ids"], a["Y"]):
        raise ValueError(f"{u['unit_id']}: recipient T_b / T_d prompts differ outside the year")
    return p


def _draw(rng) -> dict:
    chosen = holder_names(rng, 12)
    orgs = organizations(rng, 2)
    w0 = rng.randint(*WINDOW_START)
    return {"role": rng.choice(ROLES), "recipient": _history(rng, w0, chosen[:6], orgs[0]),
            "donor": _history(rng, w0, chosen[6:], orgs[1])}


def units(lm, *, seed: int, n: int, dev_units: int, max_attempts: int = 200) -> list[dict]:
    """n aligned units for this tokenizer, split into development / confirmation (`split`) by seeded hash."""
    rng, out = random.Random(seed), []
    for i in range(n):
        for _ in range(max_attempts):
            d = _draw(rng)
            el = eligible(d["recipient"], d["donor"])
            later = [p for p in el if episode(d["donor"], p[1]) > episode(d["recipient"], p[1])]
            want = later if i % 2 == 0 else [p for p in el if p not in later]
            if not want:
                continue
            tb, td = rng.choice(want)
            u = {"unit_id": f"mj-{i:03d}", **d, "T_b": tb, "T_d": td}
            try:
                unit_prompts(lm, u)
            except ValueError:
                continue
            out.append({**u, "predictions": predictions(u)})
            break
        else:
            raise ValueError(f"unit {i}: no aligned four-way unit in {max_attempts} draws")
    order = sorted(out, key=lambda x: seeded_key(seed, "split", x["unit_id"]))
    dev = {x["unit_id"] for x in order[:dev_units]}
    return [{**x, "split": "dev" if x["unit_id"] in dev else "confirm"} for x in out]
