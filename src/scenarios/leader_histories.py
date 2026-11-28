"""Token-aligned leader histories with one returning holder and controlled changes to names, dates and record order."""
from __future__ import annotations

import json
import random
from collections import Counter

from src.scenarios.fictional import FIRST, LAST, ORG_SUFFIX, chat_offsets, same_outside, tokens_in, word
from src.utils.formats import read_json, sha256_bytes
from src.utils.hashing import seeded_int

SEED = 2026102501
POOLS = (("fit", 3072), ("mean", 256), ("dev", 160), ("eval", 256))
PATTERNS = ("ABAC", "CABA", "ABCA")
Y0 = tuple(range(1900, 2000, 10))
HEADER = ("These are fictional records. Use the records to answer the question.\n"
          "Each listed interval includes both endpoint years.\n\n")
ROLE_LINE = "Role: leader\n"
STEM_TEXT = "Question: Who was the leader of "
QUESTION = STEM_TEXT + "{org} {when}? Answer with only the full name."
UNDATED = "U"
DECADES = (0, 1, 2, 3)
N_SCHEDULE = 768 * 32           # identity / time-pair fit examples per schedule (768 updates of 32)
TIME_MIX = (0.75, 0.125, 0.125)  # time pairs: answer changes / decade changes with the same answer / same decade
NAME_ROLES = ("A", "B", "C", "N", "Np", "Npp", "M", "Bs", "Cs", "TA", "TB", "TC", "FA", "FB", "FC")
VERSION = "rebound-histories-materials-v1"


def stable_hash(*parts) -> int:
    return seeded_int(*parts, digits=15)


def digest(body: dict, skip=("sha256", "model")) -> str:
    """sha256 of the materials."""
    return sha256_bytes(json.dumps({k: v for k, v in body.items() if k not in skip}, sort_keys=True).encode())


# ---------------- histories and rendering ----------------

def holders(hist) -> list[str]:
    """The holder of each decade."""
    return [hist["names"][c] for c in hist["pattern"]]


def decades_of(hist, who: str) -> list[int]:
    """Decades at which holder `who` (A / B / C) leads."""
    return [k for k, c in enumerate(hist["pattern"]) if c == who]


def swap(hist, **names):
    """The history with holders renamed (A=..., B=...) in every tenure."""
    return {**hist, "names": {**hist["names"], **names}}


def line_order(hist) -> list[int]:
    """The decade shown on each rendered record line (chronological unless the history sets an explicit order)."""
    return list(hist.get("order", DECADES))


def interval_label(hist, k: int) -> str:
    """Decade k's tenure label (shifted or replaced by tenure_filler)."""
    if hist.get("tenure_filler") is not None:
        return hist["tenure_filler"]
    a = hist["y0"] + 10 * k + hist.get("shift", 0) + (hist["line_shifts"][k] if hist.get("line_shifts") else 0)
    return f"{a}–{a + 9}"


def _lines(hist) -> list[tuple[str, str]]:
    """(label + ": ", name) of each rendered line."""
    hs = holders(hist)
    return [(f"{interval_label(hist, k)}: ", hs[k]) for k in line_order(hist)]


def render(hist, year: int | None) -> str:
    when = "in the records" if year is None else f"in {year}"
    records = "\n".join(a + b for a, b in _lines(hist))
    return HEADER + f"Organization: {hist['org']}\n{ROLE_LINE}{records}\n\n" + QUESTION.format(org=hist["org"], when=when)


def line_offsets(hist, text: str) -> list[int]:
    """Character offsets of the record lines by line ordinal."""
    pos, starts = text.index(ROLE_LINE) + len(ROLE_LINE), []
    for label, name in _lines(hist):
        if not text.startswith(label + name, pos):
            raise ValueError("record line is not where the rendering puts it")
        starts.append(pos)
        pos += len(label) + len(name) + 1
    return starts


def query_years(y0: int, key: str) -> list[int]:
    """One interior year per decade: y0 + 10k + 2..7, chosen by hash."""
    return [y0 + 10 * k + 2 + stable_hash("year", key, k) % 6 for k in DECADES]


# ---------------- prompt geometry ----------------

def prompt(lm, hist, year: int | None) -> dict:
    """input_ids and positions: names (per line ordinal), line_decade, H_A, W, Y, R, orgs."""
    text = render(hist, year)
    ids, off, s0 = chat_offsets(lm, text, unique=True)
    order, hs = line_order(hist), holders(hist)
    real = line_offsets(hist, text)
    names = []
    for k, start in zip(order, real):
        a = start + len(f"{interval_label(hist, k)}: ")
        if text[a:a + len(hs[k])] != hs[k]:
            raise ValueError("record line does not carry its holder")
        names.append(tokens_in(off, s0 + a, s0 + a + len(hs[k])))
    q0 = s0 + text.index(STEM_TEXT)
    w1 = q0 + len(f"{STEM_TEXT}{hist['org']} in")
    W = tokens_in(off, q0, w1)
    if not W or off[W[-1]][1] != w1 or off[W[0]][0] < q0 - 2:
        raise ValueError("stem tokens straddle the stem boundary")
    o1 = s0 + text.index(f"Organization: {hist['org']}\n") + len("Organization: ")
    o2 = q0 + len(STEM_TEXT)
    orgs = [tokens_in(off, o1, o1 + len(hist["org"])), tokens_in(off, o2, o2 + len(hist["org"]))]
    if year is None:
        Y = []
    else:
        ys = w1 + 1
        Y = tokens_in(off, ys, ys + len(str(year)))
        if not Y or min(Y) <= max(W) or off[Y[-1]][1] != ys + len(str(year)):
            raise ValueError("year tokens straddle the year boundary")
    R = list(range(max(Y or W) + 1, len(ids)))
    H_A = [i for p, k in enumerate(order) if hist["pattern"][k] == "A" for i in names[p]]
    return {"input_ids": ids, "names": names, "H_A": H_A, "W": W, "Y": Y, "R": R, "orgs": orgs, "year": year,
            "line_decade": order}


def line_spans(lm, hist, year: int | None) -> dict:
    """Exhaustive token cover of the year-blind prefix: header, lines[p] and H_all."""
    text = render(hist, year)
    ids, off, s0 = chat_offsets(lm, text, unique=True)
    starts = [s0 + a for a in line_offsets(hist, text)]
    q0 = s0 + text.index(STEM_TEXT)
    header = tokens_in(off, s0, starts[0])
    lines = [tokens_in(off, a, b) for a, b in zip(starts, starts[1:] + [q0])]
    p = prompt(lm, hist, year)
    flat = header + [i for line in lines for i in line] + p["W"]
    if flat != list(range(header[0], max(p["W"]) + 1)) or off[header[0]][0] < s0:
        raise ValueError("header / record lines / stem do not tile the year-blind prefix")
    if any(not set(p["names"][k]) <= set(lines[k]) for k in DECADES):
        raise ValueError("a name span lies outside its record line")
    return {"header": header, "lines": lines, "H_all": [i for line in lines for i in line], "line_decade": line_order(hist)}


def interval_spans(lm, hist, year: int | None) -> list[list[int]]:
    """Token positions of each record line's tenure label, by line ordinal."""
    text = render(hist, year)
    ids, off, s0 = chat_offsets(lm, text, unique=True)
    return [tokens_in(off, s0 + a, s0 + a + len(interval_label(hist, k)))
            for k, a in zip(line_order(hist), line_offsets(hist, text))]


# ---------------- modal token counts and drawing ----------------

def _probe_name_count(lm, name: str) -> int:
    text = HEADER + f"Organization: Probe Council\n{ROLE_LINE}1900–1909: {name}\n\n" + \
        QUESTION.format(org="Probe Council", when="in 1903")
    ids, off, s0 = chat_offsets(lm, text, unique=True)
    a = s0 + text.index(name)
    return len(tokens_in(off, a, a + len(name)))


def _org_count(lm, org: str) -> int:
    """The organisation's token count where both occurrences agree, else -1."""
    text = HEADER + f"Organization: {org}\n{ROLE_LINE}1900–1909: Mira Vale\n\n" + QUESTION.format(org=org, when="in 1903")
    ids, off, s0 = chat_offsets(lm, text, unique=True)
    a, b = s0 + text.index(org), s0 + text.rindex(org)
    c1, c2 = len(tokens_in(off, a, a + len(org))), len(tokens_in(off, b, b + len(org)))
    return c1 if c1 == c2 else -1


class _Drawer:
    """Draws units with the model's modal name and organisation token counts (counts cached per string)."""

    def __init__(self, lm):
        self.lm, self.name_counts, self.org_counts = lm, {}, {}
        names = Counter(self.name_count(f"{a} {b}") for a in FIRST for b in LAST)
        rng, orgs = random.Random(SEED + 7), Counter()
        for _ in range(400):
            orgs[_org_count(lm, f"{word(rng, 2)} {rng.choice(ORG_SUFFIX)}")] += 1
        modal = lambda c: max(c, key=lambda k: (c[k], -k))
        self.geometry = {"name_tokens": modal(names), "org_tokens": modal(orgs), "name_count_hist": dict(names),
                         "org_count_hist": dict(orgs)}

    def name_count(self, name: str) -> int:
        if name not in self.name_counts:
            self.name_counts[name] = _probe_name_count(self.lm, name)
        return self.name_counts[name]

    def names(self, rng, k: int) -> list[str]:
        """k names with pairwise-distinct first and last names, each with the modal token count."""
        for _ in range(200):
            firsts, lasts, out = rng.sample(FIRST, len(FIRST)), rng.sample(LAST, len(LAST)), []
            for f in firsts:
                if len(out) == k:
                    break
                fitting = [l for l in lasts if self.name_count(f"{f} {l}") == self.geometry["name_tokens"]]
                if not fitting:
                    continue
                l = rng.choice(fitting)
                lasts.remove(l)
                out.append(f"{f} {l}")
            if len(out) == k:
                return out
        raise ValueError("cannot draw names with the modal token count")

    def org(self, rng, avoid: set[str]) -> str:
        for _ in range(500):
            o = f"{word(rng, 2)} {rng.choice(ORG_SUFFIX)}"
            if o in avoid:
                continue
            if o not in self.org_counts:
                self.org_counts[o] = _org_count(self.lm, o)
            if self.org_counts[o] == self.geometry["org_tokens"]:
                return o
        raise ValueError("cannot draw an organization with the modal token count")

    def unit(self, rng, unit_id: str, pattern: str) -> dict:
        nm = dict(zip(NAME_ROLES, self.names(rng, len(NAME_ROLES))))
        org = self.org(rng, set())
        org_t = self.org(rng, {org})
        org_f = self.org(rng, {org, org_t})
        y0 = rng.choice(Y0)
        trio = lambda a, b, c: {"A": nm[a], "B": nm[b], "C": nm[c]}
        recipient = {"org": org, "y0": y0, "pattern": pattern, "names": trio("A", "B", "C")}
        sp = rng.choice([p for p in PATTERNS if p != pattern])
        sy = rng.choice([y for y in Y0 if y != y0])
        source = {"org": org, "y0": sy, "pattern": sp, "names": trio("A", "Bs", "Cs")}
        time_donor = {"org": org_t, "y0": y0, "pattern": rng.choice(PATTERNS), "names": trio("TA", "TB", "TC")}
        foreign = {"org": org_f, "y0": rng.choice(Y0), "pattern": rng.choice(PATTERNS), "names": trio("FA", "FB", "FC")}
        return {"unit_id": unit_id, "recipient": recipient, "source": source, "time_donor": time_donor,
                "foreign": foreign, "N": nm["N"], "Np": nm["Np"], "Npp": nm["Npp"], "M": nm["M"],
                "years": query_years(y0, unit_id), "source_years": query_years(sy, unit_id + "|src"),
                "foreign_years": query_years(foreign["y0"], unit_id + "|for")}


# ---------------- variants and alignment ----------------

def variants(u) -> dict:
    """{(kind, decade): (history, year)} of all recipient, swap, time-donor, source and foreign prompts."""
    r, ys = u["recipient"], u["years"]
    out = {("rec", k): (r, ys[k]) for k in DECADES}
    out[("rec", UNDATED)] = (r, None)
    for k in DECADES:
        out[("aswap", k)] = (swap(r, A=u["N"]), ys[k])
        out[("bswap", k)] = (swap(r, B=u["Np"]), ys[k])
        out[("dswap", k)] = (swap(r, A=u["N"], B=u["Np"]), ys[k])
        out[("td", k)] = (u["time_donor"], ys[k])
    out[("same", 0)] = (u["source"], u["source_years"][0])
    out[("wrong", 0)] = (swap(u["source"], A=u["M"]), u["source_years"][0])
    out[("foreign", 0)] = (u["foreign"], u["foreign_years"][0])
    return out


def unit_prompts(lm, u) -> dict:
    """Prompt geometry of every variant, alignment asserted."""
    prompts = {k: prompt(lm, h, y) for k, (h, y) in variants(u).items()}
    check_alignment(u, prompts)
    return prompts


def check_alignment(u, prompts: dict) -> None:
    uid, r0 = u["unit_id"], prompts[("rec", 0)]
    n = len(r0["input_ids"])
    at = lambda key, P: [prompts[key]["input_ids"][i] for i in P]
    for key, g in prompts.items():
        if key[1] == UNDATED:
            continue
        if len(g["input_ids"]) != n or any(g[f] != r0[f] for f in ("W", "Y", "R")):
            raise ValueError(f"{uid}: {key} geometry differs (length / W / Y / R)")
        if [len(x) for x in g["names"]] != [len(x) for x in r0["names"]]:
            raise ValueError(f"{uid}: {key} name token counts differ")
    for k in DECADES[1:]:
        if not same_outside(r0["input_ids"], prompts[("rec", k)]["input_ids"], r0["Y"]):
            raise ValueError(f"{uid}: recipient decade prompts differ outside Y")
    U = prompts[("rec", UNDATED)]
    if U["W"] != r0["W"] or at(("rec", UNDATED), U["W"]) != at(("rec", 0), r0["W"]) \
            or U["input_ids"][:min(U["W"])] != r0["input_ids"][:min(r0["W"])]:
        raise ValueError(f"{uid}: undated stem differs")
    for kind, roles in (("aswap", "A"), ("bswap", "B"), ("dswap", "AB")):
        for k in DECADES:
            base, donor = prompts[("rec", k)], prompts[(kind, k)]
            changed = [i for d, c in enumerate(u["recipient"]["pattern"]) if c in roles for i in base["names"][d]]
            if not same_outside(base["input_ids"], donor["input_ids"], changed):
                raise ValueError(f"{uid}: {kind} donor differs outside the replaced names")
            if donor["H_A"] != base["H_A"]:
                raise ValueError(f"{uid}: {kind} H_A positions differ")
    for kind in ("same", "wrong"):
        if at((kind, 0), prompts[(kind, 0)]["W"]) != at(("rec", 0), r0["W"]):
            raise ValueError(f"{uid}: {kind}-name source W tokens differ")
    for k in DECADES:
        if at(("td", k), prompts[("td", k)]["R"]) != at(("rec", k), prompts[("rec", k)]["R"]):
            raise ValueError(f"{uid}: time donor R tokens differ")
    f, org_w = prompts[("foreign", 0)], set(r0["orgs"][1])
    if not same_outside(at(("rec", 0), r0["W"]), at(("foreign", 0), f["W"]),
                        [j for j, i in enumerate(r0["W"]) if i in org_w]):
        raise ValueError(f"{uid}: foreign stem differs outside the org")


def geometry(prompts: dict) -> dict:
    r0, U = prompts[("rec", 0)], prompts[("rec", UNDATED)]
    return {"length": len(r0["input_ids"]), "W": r0["W"], "Y": r0["Y"], "R": r0["R"],
            "length_undated": len(U["input_ids"]), "R_undated": U["R"], "name_line_positions": r0["names"]}


def ids_digest(prompts: dict) -> str:
    """sha256 of every prompt's token ids, keyed "kind|decade"."""
    return digest({"|".join(map(str, k)): v["input_ids"] for k, v in sorted(prompts.items(), key=lambda kv: str(kv[0]))}, ())


def inventory(u) -> dict[str, str]:
    """Every name of a unit by role: A, B, C, B', C', N, N', N'', M, the time donor's and the foreign history's."""
    out = {c: u["recipient"]["names"][c] for c in "ABC"}
    out.update(Bs=u["source"]["names"]["B"], Cs=u["source"]["names"]["C"], N=u["N"], Np=u["Np"], Npp=u["Npp"], M=u["M"])
    out.update({f"T{c}": u["time_donor"]["names"][c] for c in "ABC"})
    out.update({f"F{c}": u["foreign"]["names"][c] for c in "ABC"})
    return out


# ---------------- fit schedules ----------------

def time_pairs(u) -> tuple[list, list, list]:
    """(recipient decade b, donor decade d) pairs: the answer changes; the decade changes with the same answer; same decade."""
    hs = holders(u["recipient"])
    change = [(b, d) for b in DECADES for d in DECADES if b != d and hs[b] != hs[d]]
    same_answer = [(b, d) for b in DECADES for d in DECADES if b != d and hs[b] == hs[d]]
    return change, same_answer, [(b, b) for b in DECADES]


def _draw_quota(rng, pool, q) -> list:
    got = []
    while len(got) < q:
        got += rng.sample(pool, min(len(pool), q - len(got)))
    return got


def _batches(rng, examples, batch):
    rng.shuffle(examples)
    return [examples[i:i + batch] for i in range(0, len(examples), batch)]


def identity_schedule(units, kinds, seed, n=N_SCHEDULE, batch=32) -> list:
    """n examples (unit, decade, kind) in equal quotas per kind, shuffled into batches."""
    rng = random.Random(seed)
    examples = []
    for i, kind in enumerate(kinds):
        quota = n // len(kinds) + (1 if i < n % len(kinds) else 0)
        examples += _draw_quota(rng, [(u["unit_id"], d, kind) for u in units for d in DECADES], quota)
    return _batches(rng, examples, batch)


def time_schedule(units, seed, n=N_SCHEDULE, batch=32) -> list:
    rng = random.Random(seed)
    pools = [[], [], []]
    for u in units:
        for i, pairs in enumerate(time_pairs(u)):
            pools[i] += [(u["unit_id"], b, d) for b, d in pairs]
    quota = [round(n * f) for f in TIME_MIX]
    quota[0] = n - quota[1] - quota[2]
    examples = [x for pool, q in zip(pools, quota) for x in _draw_quota(rng, pool, q)]
    return _batches(rng, examples, batch)


def dev_trials(units) -> dict:
    """Development trials (A/B decades, change pairs, held-out CE quotas per mixture)."""
    out = {"A": [], "B": [], "time": [], "ce_identity_A": [], "ce_identity": [], "ce_time": []}
    order = sorted(units, key=lambda u: stable_hash("dev-ce-order", u["unit_id"]))
    n = len(order)
    q_sa, q_sd = round(n * TIME_MIX[1]), round(n * TIME_MIX[2])
    category = {u["unit_id"]: 0 if i < n - q_sa - q_sd else 1 if i < n - q_sd else 2 for i, u in enumerate(order)}
    kind = {u["unit_id"]: ("A", "B", "AB")[i % 3] for i, u in enumerate(order)}
    for u in units:
        uid, r = u["unit_id"], u["recipient"]
        out["A"] += [(uid, k) for k in decades_of(r, "A")]
        out["B"] += [(uid, k) for k in decades_of(r, "B")]
        pairs = time_pairs(u)
        out["time"] += [(uid, b, d) for b, d in sorted(pairs[0], key=lambda p: stable_hash("dev-time", uid, *p))[:2]]
        k0 = stable_hash("dev-ce", uid) % 4
        out["ce_identity_A"].append((uid, k0, "A"))
        out["ce_identity"].append((uid, k0, kind[uid]))
        own = pairs[category[uid]]
        out["ce_time"].append((uid, *own[stable_hash("dev-ce-time", uid) % len(own)]))
    return out


# ---------------- materials ----------------

def build(lm, *, seed: int = SEED, pools=POOLS, max_attempts: int = 50) -> dict:
    """Aligned materials per pool, shared geometry, fit schedules, dev trials and sha256."""
    drawer = _Drawer(lm)
    rng = random.Random(seed)
    units, redraws, shared = [], Counter(), None
    for pool, n in pools:
        for i in range(n):
            uid = f"{pool}-{i:04d}"
            for attempt in range(max_attempts):
                u = drawer.unit(rng, uid, PATTERNS[i % 3])
                try:
                    prompts = unit_prompts(lm, u)
                    g = geometry(prompts)
                    if shared is None:
                        shared = g
                    elif g != shared:
                        raise ValueError("model geometry differs")
                except ValueError as e:
                    redraws[str(e).split(": ", 1)[-1][:60]] += 1
                    continue
                units.append({**u, "pool": pool, "attempt": attempt, "ids_sha256": ids_digest(prompts)})
                break
            else:
                raise ValueError(f"{uid}: no aligned unit in {max_attempts} draws")
    by = {p: [u for u in units if u["pool"] == p] for p, _ in pools}
    body = {"version": VERSION, "seed": seed, "geometry": {**shared, **drawer.geometry},
            "pools": {p: len(v) for p, v in by.items()}, "redraws": dict(redraws), "units": units,
            "schedules": {"identity_A": identity_schedule(by["fit"], ("A",), seed + 1),
                          "identity_all": identity_schedule(by["fit"], ("A", "B", "AB"), seed + 2),
                          "time": time_schedule(by["fit"], seed + 4)} if by.get("fit") else {},
            "dev_trials": dev_trials(by.get("dev", []))}
    body = json.loads(json.dumps(body))   # the digest is of the saved form (string keys, lists)
    body["sha256"] = digest(body)
    return body


def check_materials(materials: dict) -> None:
    if digest(materials) != materials["sha256"]:
        raise ValueError("materials digest mismatch")


def load(path) -> dict:
    """Saved materials, digest checked."""
    materials = read_json(path)
    check_materials(materials)
    return materials


def verified_prompts(lm, u) -> dict:
    """A unit's prompts, with its token ids checked against the materials (tokenizer or template drift)."""
    prompts = unit_prompts(lm, u)
    if ids_digest(prompts) != u["ids_sha256"]:
        raise ValueError(f"{u['unit_id']}: prompt token ids differ from the materials")
    return prompts
