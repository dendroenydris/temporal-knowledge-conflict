"""Fictional keeper registries for in-context content formation and routing (two addresses, two periods,
time-invariant name/city and period attributes badge/colour/seal)."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from src.scenarios.fictional import drawn_names, token_count, tokens_in, word
from src.utils.draws import draw
from src.utils.hashing import seeded_int

RECORDED_SEED_PREFIX = "CF"   # recorded seed identity of the queried-holder swap

READS = ("badge", "colour", "seal", "name", "city")
PERIOD_READS = ("badge", "colour", "seal")
K_READS = ("name", "city")
ATTR = {"badge": 0, "colour": 1, "seal": 2}
QUESTION = {"badge": "What is this keeper's badge number? Return only the number.",
            "colour": "What is this keeper's colour? Return only the colour.",
            "seal": "What is this keeper's seal? Return only the seal.",
            "name": "What is this keeper's name? Return only the name.",
            "city": "What is this keeper's home city? Return only the city."}
PREFIX = {"badge": "The badge number is", "colour": "The colour is", "seal": "The seal is",
          "name": "The keeper's name is", "city": "The home city is"}  # forced assistant prefix per read
HEADER = ("These are fictional records. Use the records to answer the question.\n"
          "Each listed interval includes both endpoint years.\n\n")
TRIES = 20000   # draws per token-length-constrained value
STREETS = ("Lane", "Row", "Court", "Yard")
COLOUR_POOL = ("red", "blue", "green", "yellow", "black", "white", "brown", "grey", "orange", "purple", "pink", "gold",
               "silver", "violet", "amber", "teal")
SEAL_POOL = ("anchor", "lantern", "crown", "arrow", "bell", "candle", "compass", "dragon", "eagle", "feather", "flame",
             "hammer", "key", "lion", "moon", "oak", "owl", "rose", "shield", "star", "sword", "tower", "wheel", "wolf",
             "bridge", "ship", "tree", "horse")
N_COLOURS, N_SEALS = 12, 24
READ_STEM_TEXT = "What is this keeper's"   # the read question's stem, shared by every read


def pools(tokenizer) -> tuple[list[str], list[str]]:
    """The first 12 single-token colours and 24 single-token seals of this tokenizer, in pool order."""
    one = lambda w: token_count(tokenizer, w) == 1
    c = [w for w in COLOUR_POOL if one(w)][:N_COLOURS]
    s = [w for w in SEAL_POOL if one(w)][:N_SEALS]
    if len(c) < N_COLOURS or len(s) < N_SEALS:
        raise ValueError(f"tokenizer has too few single-token colours/seals ({len(c)}, {len(s)})")
    return c, s


def _values(rng, colours, seals, constant):
    """{table: {addr: [[badge, colour, seal] per period]}} for R and D."""
    k = 2 * 2 * (1 if constant else 2)
    b, c, s = rng.sample(range(100, 1000), k), rng.sample(colours, k), rng.sample(seals, k)
    it = iter(range(k))
    out = {"R": {}, "D": {}}
    for table in ("R", "D"):
        for ak in ("a", "a2"):
            if constant:
                i = next(it)
                out[table][ak] = [[b[i], c[i], s[i]]] * 2
            else:
                i, j = next(it), next(it)
                out[table][ak] = [[b[i], c[i], s[i]], [b[j], c[j], s[j]]]
    return out


def make_unit(rng, tokenizer, uid, colours, seals, constant) -> dict:
    """One keeper unit with token-length-constrained addresses, names and cities, counterbalanced by uid hash."""
    nt = lambda s: token_count(tokenizer, s)
    addr = []
    while len(addr) < 2:
        x = draw(lambda: f"{word(rng, 2)} {rng.choice(STREETS)}", lambda x: nt(x) == 2, tries=TRIES, what="two-token address")
        if x not in addr and x.split()[0] not in [y.split()[0] for y in addr]:
            addr.append(x)
    names = drawn_names(rng, tokenizer, 2, tries=TRIES)
    cities = []
    while len(cities) < 2:
        cty = draw(lambda: word(rng, 2), lambda x: nt(x) == 2, tries=TRIES, what="two-token city")
        if cty not in cities and cty not in " ".join(names + addr):
            cities.append(cty)
    y0 = rng.randint(1950, 2010)
    L0, L1 = rng.randint(4, 8), rng.randint(4, 8)
    periods = [[y0, y0 + L0 - 1], [y0 + L0, y0 + L0 + L1 - 1]]
    t = [rng.randint(p[0] + 1, p[1] - 1) for p in periods]
    vals = _values(rng, colours, seals, constant)
    order = [("a", 0), ("a", 1), ("a2", 0), ("a2", 1)]
    rng.shuffle(order)
    swap = seeded_int(RECORDED_SEED_PREFIX, "queried", uid, digits=8) % 2
    if swap:
        addr, names, cities = addr[::-1], names[::-1], cities[::-1]
    return {"unit": uid, "constant": constant, "queried_slot": swap,
            "addr": {"a": addr[0], "a2": addr[1]}, "holder": {"a": names[0], "a2": names[1]},
            "city": {"a": cities[0], "a2": cities[1]}, "periods": periods, "t": t,
            "R": vals["R"], "D": vals["D"], "order": [list(x) for x in order]}


def direction(k) -> tuple[int, int]:
    """(t_b, t_d) period indices of the k-th unit: one direction per unit, alternating with unit order."""
    return ((0, 1), (1, 0))[k % 2]


def lines_of(u, table) -> list[tuple]:
    """[(address key, period)] in the line order of `table`."""
    order = [tuple(x) for x in u["order"]]
    swap = None
    if table.startswith("Spp"):
        b = int(table[3])
        swap = (("a", b), ("a2", b))
    elif table.startswith("Sp"):
        d = int(table[3])
        swap = (("a", d), ("a2", d))
    elif table.startswith("S"):
        b, d = int(table[1]), int(table[2])
        swap = (("a", d), ("a2", b))
    elif table == "Pp":
        swap = (("a2", 0), ("a2", 1))
    if swap:
        i, j = order.index(swap[0]), order.index(swap[1])
        order[i], order[j] = order[j], order[i]
    return order


def table_values(u, table) -> dict:
    """{addr: [[badge, colour, seal] per period]} a table shows."""
    R = u["R"]
    return {"D": u["D"], "Dpp": {"a": [R["a"][1], R["a"][0]], "a2": R["a2"]},
            "Dp": {"a": R["a2"], "a2": R["a"]}, "Do": {"a": R["a"], "a2": [R["a2"][1], R["a2"][0]]}}.get(table, R)


def render(u, key, read) -> tuple[str, str]:
    """(user-turn text, queried address) of prompt key and read."""
    table, p = key.split("@")
    p = int(p)
    vals = table_values(u, table)
    rec = []
    for k, (ak, per) in enumerate(lines_of(u, table)):
        y0, y1 = u["periods"][per]
        b, c, s = vals[ak][per]
        rec.append(f"Line {k + 1}: {u['addr'][ak]}, {y0}–{y1}: keeper {u['holder'][ak]} of {u['city'][ak]}; "
                   f"badge {b}; colour {c}; seal {s}.")
    year, addr = u["t"][p], u["addr"]["a2" if table == "Relay" else "a"]
    if table == "YA":
        q = f"Question: Consider the keeper of {addr}. The year is {year}."
    else:
        q = f"Question: {'During' if table == 'Pp' else 'In'} {year}, consider the keeper of {addr}."
    return HEADER + "\n".join(rec) + "\n\n" + q + "\n" + QUESTION[read], addr


def inventory(u, read) -> dict:
    """{value: [cells]} of the read's answer inventory."""
    out = {}
    if read in K_READS:
        for ak in ("a", "a2"):
            out.setdefault(str((u["holder"] if read == "name" else u["city"])[ak]), []).append(f"K.{ak}")
        return out
    f = ATTR[read]
    for table in ("R", "D"):
        for ak in ("a", "a2"):
            for p in (0, 1):
                out.setdefault(str(u[table][ak][p][f]), []).append(f"{table}.{ak}.{p}")
    return out


def correct_value(u, key, read) -> str:
    """Answer value asked for by prompt key and read."""
    table, p = key.split("@")
    ak = "a2" if table == "Relay" else "a"
    if read in K_READS:
        return str((u["holder"] if read == "name" else u["city"])[ak])
    return str(table_values(u, table)[ak][int(p)][ATTR[read]])


def cased(v, case) -> str:
    return v[:1].upper() + v[1:] if case == "capitalized" else v


def emitted_text(v, form) -> str:
    return form["sep"] + cased(v, form["case"]) + form["tail"]


def emitted_match(ids, want, stop_ids) -> bool:
    """Generated ids equal the scored continuation (different stop token allowed)."""
    return ids == want or (len(ids) == len(want) and ids[:-1] == want[:-1] and ids[-1] in stop_ids)


@dataclass(frozen=True)
class KeeperPrompt:
    """Rendered keeper prompt with token offsets and character anchors."""
    input_ids: list
    offsets: list
    text: str
    records: int
    question: int
    address: tuple
    read: int

    def token_at(self, ch: int) -> int:
        return next(i for i, (x, y) in enumerate(self.offsets) if x <= ch < y)


def keeper_prompt(lm, u, key, read, prefix=None) -> KeeperPrompt:
    """Prompt key and read rendered for `lm` with forced answer prefix."""
    text, addr = render(u, key, read)
    ids0 = list(lm.tokenize(text).input_ids)
    rendered = lm.render_chat(text)
    full = rendered + (prefix or PREFIX[read])
    enc = lm.tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    if ids[:len(ids0)] != ids0 or len(ids) <= len(ids0):
        raise ValueError("forced prefix changed the chat tokenization")
    s0 = rendered.index(text)
    question = s0 + text.index("Question:")
    a0 = s0 + text.index(addr, question - s0)
    a1 = a0 + len(addr)
    if full[a1] != ".":
        raise ValueError("query clause does not end right after the address")
    return KeeperPrompt(input_ids=ids, offsets=[tuple(o) for o in enc["offset_mapping"]], text=full,
                        records=s0 + text.index("Line 1:"), question=question, address=(a0, a1),
                        read=s0 + text.index(QUESTION[read], a1 - s0))


def registry(lm, u, key, read, prefix=None) -> dict:
    """Position groups (OPEN, H, Y, Z, A, c_addr, c_del, read_stem/rest/tail) of one keeper prompt."""
    p = keeper_prompt(lm, u, key, read, prefix)
    off, (a0, a1), full = p.offsets, p.address, p.text
    year = str(u["t"][int(key.split("@")[1])])
    year_end = full.index(year, p.question) + len(year)
    T, H0, Q0 = len(p.input_ids), p.token_at(p.records), p.token_at(p.question)
    yl, c, A = p.token_at(year_end - 1), p.token_at(a1), tokens_in(off, a0, a1)
    rq, qt = p.token_at(p.read + len(READ_STEM_TEXT) - 1), p.token_at(p.read + len(QUESTION[read]) - 1)
    g = {"OPEN": list(range(0, H0)), "H": list(range(H0, Q0)), "Y": list(range(Q0, yl + 1)), "Z": list(range(yl + 1, A[0])),
         "A": list(range(A[0], A[-1] + 1)), "c_addr": [A[-1]], "c_del": [c], "read_stem": list(range(c + 1, rq + 1)),
         "read_rest": list(range(rq + 1, qt + 1)), "read_tail": list(range(qt + 1, T))}
    return {"key": key, "read": read, "input_ids": p.input_ids, "T": T, "groups": g, "prompt": p}


def carrier(reg, site) -> dict:
    """Registry viewed from carrier `site` (c_del or c_addr), checking token boundaries."""
    p = reg["prompt"]
    off, (a0, a1) = p.offsets, p.address
    Q0 = p.token_at(p.question)
    if off[Q0][0] < p.question:
        raise ValueError("a token straddles the separator and 'Question:'")
    if site == "c_del":
        c = p.token_at(a1)
        if off[c][1] > p.read or any(not ch.isspace() for ch in p.text[a1 + 1:off[c][1]]) or off[c][0] < a1:
            raise ValueError("c_del merges address or read characters")
    else:
        c = p.token_at(a1 - 1)
        if off[c][1] > a1 or off[c][0] < a0:
            raise ValueError("c_addr straddles the address")
    if not reg["groups"]["H"] or Q0 >= c or c + 1 >= reg["T"]:
        raise AssertionError(f"position sets do not partition the prompt in order (T={reg['T']}, c={c})")
    return {**reg, "site": site, "Q": list(range(Q0, c)), "c": c, "RG_start": c + 1}


def labels(u, read, b, d) -> dict:
    """Named answer values for direction (t_b, t_d): period reads r_b/r_d/o_b/o_d/D_b/D_d or K/K'."""
    if read in K_READS:
        src = u["holder"] if read == "name" else u["city"]
        return {"K": str(src["a"]), "K'": str(src["a2"])}
    f, R, D = ATTR[read], u["R"], u["D"]
    return {"r_b": str(R["a"][b][f]), "r_d": str(R["a"][d][f]), "o_b": str(R["a2"][b][f]), "o_d": str(R["a2"][d][f]),
            "D_b": str(D["a"][b][f]), "D_d": str(D["a"][d][f])}


def capture_form(texts, read, correct, prefix=None) -> dict:
    """Modal emitted continuation (sep, case, tail) after the forced prefix."""
    pats = Counter()
    for t, v in zip(texts, correct):
        lo = t.lower().find(str(v).lower())
        if lo < 0:
            continue
        sep, got, tail = t[:lo], t[lo:lo + len(str(v))], t[lo + len(str(v)):]
        if sep.strip():
            continue
        case = "capitalized" if got != str(v) and got == cased(str(v), "capitalized") else "as_listed"
        pats[(sep, case, tail)] += 1
    base = {"read": read, "prefix": prefix or PREFIX[read]}
    if not pats:
        return {**base, "sep": " ", "case": "as_listed", "tail": "", "share": 0.0, "n": len(texts), "fallback": True}
    (sep, case, tail), k = pats.most_common(1)[0]
    return {**base, "sep": sep, "case": case, "tail": tail, "share": k / max(1, len(texts)), "n": len(texts),
            "fallback": False, "patterns": [[list(p), c] for p, c in pats.most_common(5)]}
