"""Lenient name matching and resolution of an answer to one holder of a history.

A name table maps an identity to its alias token lists (from saved Wikidata entity responses; never fetched).
Matching tiers, strongest first: exact, token_subset, surname_given, unique_short, fuzzy. A placeholder answer
("Person 3") matches only exactly; the question's subject in the answer is no evidence for a holder.
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from src.core.answer.parse import PEERAGES, POSTNOMINALS, TITLES, clean_answer, is_placeholder, mask_subject, toks
from src.utils.formats import read_json

TIERS = ("exact", "token_subset", "surname_given", "unique_short", "fuzzy")
NAME_PARTICLES = {"of", "de", "da", "do", "dos", "das", "del", "della", "di", "du", "la", "le", "van", "von", "der",
                  "den", "ter", "y", "e", "i", "bin", "ibn", "bint", "al", "el"}
# words that end a name on either side ("... in 2010 was Stephen Harper", "Person: Theresa May")
NOT_NAME = {"was", "is", "are", "were", "be", "been", "the", "a", "an", "and", "or", "in", "on", "at", "by", "for", "to",
            "as", "from", "with", "under", "after", "before", "during", "then", "also", "who", "its", "it", "this",
            "that", "answer", "name", "person", "year", "current", "currently", "incumbent", "holder", "officeholder",
            "served", "known"}
# a word after the name that makes the answer a thing named after the person ("Robert Koch Institute")
NON_PERSON_HEADS = {"institute", "institution", "university", "college", "school", "academy", "foundation", "company",
                    "corporation", "corp", "inc", "ltd", "group", "party", "prize", "award", "medal", "trophy", "cup",
                    "hospital", "clinic", "centre", "center", "museum", "library", "society", "association", "bank",
                    "airport", "stadium", "arena", "building", "tower", "street", "avenue", "road", "square", "bridge",
                    "park", "memorial", "trust", "fund", "agency", "ministry", "council", "committee", "administration",
                    "government", "cabinet", "doctrine", "plan", "act", "law", "treaty", "station", "port", "city",
                    "town", "province", "county", "island", "ship", "class"}
SLOT_NEAR = 0.8      # token ratio at which an answer token is a spelling variant of one of the person's own tokens
FUZZY_NAME = 0.88    # whole-name ratio of the fuzzy tier
_ORDINAL = re.compile(r"\d+(st|nd|rd|th)")
_ROMAN = re.compile(r"[ivx]+")


@dataclass(frozen=True)
class Match:
    identity: str | None
    tier: str | None
    status: str          # "unique", "ambiguous" or "none"


@dataclass(frozen=True)
class Resolution:
    identity: str | None
    tier: str | None     # a match tier, "tiered_<tier>", "strict", "in-history-ambiguous", "in-history-fuzzy", "ambiguous"


# ---- names ----

def load_names(qids, caches, *, fallback=None) -> dict[str, list[list[str]]]:
    """Alias token lists of `qids` from saved `wbgetentities` responses (JSON objects of request -> response). Caches
    are merged in order, a later cache replacing an identity's labels or aliases. An identity without labels takes
    `fallback` (qid -> {"canonical", "aliases"}) when given, else no names if a cache records it as missing in
    Wikidata; any other missing identity is an error."""
    return {q: name_tokens(e) for q, e in _named_entities(qids, caches, fallback).items()}


def name_surfaces(qids, caches, *, fallback, labels) -> dict[str, dict]:
    """qid -> {"canonical", "aliases"}: the surfaces a holder is scored under. The canonical name is the English label,
    else the statement label (`labels`), else any label; aliases are labels and aliases written exactly as in the
    entity, one per distinct token list, in name-table order with Latin-script surfaces first. Entities as in
    `load_names`."""
    out = {}
    for q, e in _named_entities(qids, caches, fallback).items():
        values = [v.get("value", "") for v in e.get("labels", {}).values()]
        canonical = (e.get("labels", {}).get("en", {}).get("value") or labels.get(q)
                     or next((v for v in values if v), None))
        values += [a.get("value", "") for al in e.get("aliases", {}).values() for a in al]
        by_tokens = {}
        for v in values:
            if name_like(v):
                by_tokens.setdefault(tuple(toks(v)), v)
        aliases = [by_tokens[tuple(t)] for t in name_tokens(e) if t and tuple(t) in by_tokens]
        aliases.sort(key=lambda v: not _latin(v))
        out[q] = {"canonical": canonical, "aliases": [a for a in aliases if a != canonical]}
    return out


def display_names(caches, inventory) -> dict[str, str]:
    """qid -> the name a prompt shows for it: the inventory's canonical name, else the first English label of the
    saved entity responses; bare ids are unusable and left out."""
    out = {}
    for path in caches:
        if Path(path).exists():
            for v in read_json(path).values():
                for q, d in ((v or {}).get("entities") or {}).items():
                    label = (d.get("labels") or {}).get("en", {}).get("value")
                    if label:
                        out.setdefault(q, label)
    usable = lambda x: bool(x) and not re.fullmatch(r"Q\d+", x.strip())
    for r in inventory:
        for c in r["historical"] + r["foils"]:
            if usable(c["canonical"]):
                out[c["candidate_id"]] = c["canonical"]
    return {q: x for q, x in out.items() if usable(x)}


def name_like(value: str) -> bool:
    """Letters, marks, whitespace and ordinary name punctuation only."""
    return bool(value) and all(c.isspace() or unicodedata.category(c)[0] in {"L", "M"} or c in {".", "-", "'", "’"}
                               for c in value)


def _latin(value):
    letters = [c for c in value if unicodedata.category(c).startswith("L")]
    return bool(letters) and all(unicodedata.name(c, "").startswith("LATIN") for c in letters)


def _named_entities(qids, caches, fallback) -> dict[str, dict]:
    entities, reported_missing = defaultdict(dict), set()
    for path in caches:
        for q, d in _cached_entities(path).items():
            if d.get("missing"):
                reported_missing.add(q)
            entities[q].update({k: v for k, v in d.items() if k != "missing"})
    out, missing = {}, []
    for q in sorted(set(qids)):
        e = entities.get(q, {})
        if "labels" not in e and fallback and (fallback.get(q) or {}).get("canonical"):
            f = fallback[q]
            e = {"labels": {"en": {"value": f["canonical"]}}, "aliases": {"en": [{"value": s} for s in f["aliases"]]}}
        if "labels" not in e and q in reported_missing:
            e = {}
        elif "labels" not in e:
            missing.append(q)
            continue
        out[q] = e
    if missing:
        raise KeyError(f"{len(missing)} identities missing from the name caches: {missing[:5]}")
    return out


def name_tokens(entity: dict) -> list[list[str]]:
    surfaces = {e.get("value", "") for e in entity.get("labels", {}).values()}
    surfaces |= {a.get("value", "") for al in entity.get("aliases", {}).values() for a in al}
    return [list(t) for t in sorted({tuple(toks(x)) for x in surfaces if x})]


def _cached_entities(path) -> dict[str, dict]:
    """qid -> claims, labels, aliases (and missing) of one saved cache, parsed once per file version; read only."""
    path = Path(path)
    if not path.exists():
        return {}
    stat = path.stat()
    return _parsed_cache(str(path.resolve()), stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=16)
def _parsed_cache(path: str, mtime_ns: int, size: int) -> dict[str, dict]:
    ents = defaultdict(dict)
    for v in read_json(path).values():
        for q, d in (v or {}).get("entities", {}).items():
            ents[q].update({k: d[k] for k in ("claims", "labels", "aliases") if k in d})
            if "missing" in d:
                ents[q]["missing"] = True
    return dict(ents)


# ---- one person's names ----

@lru_cache(maxsize=200000)
def ratio(x: str, y: str) -> float:
    """difflib ratio, order-normalised and memoised (answers repeat the same names many times)."""
    if x > y:
        x, y = y, x
    return difflib.SequenceMatcher(None, x, y).ratio()


def name_variants(tokens) -> list[list[str]]:
    """Personal name and peerage designation of a token list, titles and postnominals dropped. Territorial tokens and
    regnal numerals are kept: they distinguish titles."""
    return _name_variants(tuple(tokens))


@lru_cache(maxsize=65536)
def _name_variants(tokens):
    t = [w for w in tokens if w not in POSTNOMINALS]
    while t and (t[0] in TITLES | PEERAGES or _ORDINAL.fullmatch(t[0])):
        t = t[1:]
    variants = [t] if t else []
    for i, w in enumerate(t):
        if w in PEERAGES and i:
            personal = t[:i]
            if personal and _ORDINAL.fullmatch(personal[-1]):
                personal = personal[:-1]
            variants.extend(v for v in (personal, t[i + 1:]) if v)
    return variants


def short_name_match(a, names) -> bool:
    """Surname (or peerage head) alone; the caller requires it to be unique in the history."""
    for av in name_variants(a):
        if len(av) != 1 or len(av[0]) < 3 or _ROMAN.fullmatch(av[0]):
            continue
        for n in names:
            for nv in name_variants(n):
                surname = nv[nv.index("of") - 1] if "of" in nv and nv.index("of") else nv[-1]
                if av[0] == surname:
                    return True
    return False


def name_conflicts(a, names) -> dict[str, list[str]]:
    """How answer tokens `a` relate to ONE person named by `names` (all its aliases). The person's name in the answer is
    the block from its first to its last token that is (a spelling variant of) one of the person's own tokens. Returns
    {"given": a different name-like token left of the block, "head": a non-person head noun right after it,
    "extended": added name tokens inside or right of the block (a middle or maternal surname: same person),
    "other_surname": a different surname after a block holding only the person's given names}."""
    vocab = {w for n in names for w in n}
    near = lambda x: x in vocab or any(len(v) >= 3 and (ratio(x, v) >= SLOT_NEAR
                                                        or len(x) >= 3 and (x.startswith(v) or v.startswith(x)))
                                       for v in vocab)
    skip = lambda x: len(x) <= 2 or x in NAME_PARTICLES or x in POSTNOMINALS
    stop = lambda x: x in TITLES or x in PEERAGES or x in NOT_NAME or bool(re.fullmatch(r"\d+(st|nd|rd|th)?|[ivx]+", x))
    # a title word that is this person's own alias token is a name ("Horace King")
    name_like = lambda x: not skip(x) and (not stop(x) or (x in TITLES and near(x)))
    out = {"given": [], "head": [], "extended": [], "other_surname": []}
    inside = [i for i, x in enumerate(a) if name_like(x) and near(x) and not (i and a[i - 1] == "of")]
    if not inside:
        return out
    lo, hi = inside[0], inside[-1]
    for i in range(lo - 1, -1, -1):
        if stop(a[i]):
            break
        if not skip(a[i]):
            if not near(a[i]):
                out["given"].append(a[i])
            break
    right = [x for x in a[hi + 1:] if not skip(x)]
    if right and right[0] in NON_PERSON_HEADS:
        out["head"].append(right[0])
    out["extended"] = [x for x in a[lo:hi + 1] + right if name_like(x) and not near(x) and x not in NON_PERSON_HEADS]
    # The block holds only given names when its last token ends at most one alias, opens one, and a longer alias
    # continues it with a recurring surname ("Christopher John Hipkins"); a different surname after it is another person.
    multi = [n for n in names if len([x for x in n if name_like(x)]) >= 2]
    last = Counter(n[-1] for n in multi)
    blk = [x for x in a[lo:hi + 1] if name_like(x)]
    given_only = bool(blk) and last[blk[-1]] < 2 and any(n[0] == blk[-1] for n in multi) and any(
        len(n) > len(blk) and list(n[:len(blk)]) == list(blk) and last[n[len(blk)]] >= 2 for n in multi)
    out["other_surname"] = [x for x in right if name_like(x) and not near(x) and x not in NON_PERSON_HEADS][:1] \
        if given_only else []
    return out


def foreign_names(a, names) -> list[str]:
    """Tokens that make `a` a different person (or no person) than the one named `names`."""
    c = name_conflicts(a, names)
    return c["given"] + c["head"]


def extended_name(a, names) -> bool:
    """True when `a` names the person with added name tokens that are none of the person's own."""
    return any(name_conflicts(av, names)["extended"] for av in name_variants(a))


def name_tier(a, names, alt=None, refuse=True) -> str | None:
    """Strongest tier of answer tokens `a` against the aliases of ONE person. A token-level tier is refused when the
    answer names a different person or no person (in `a` and, if given, in the written-order tokens `alt`) or adds a
    different surname after the person's given names. refuse=False gives the unrefused tier (for ties)."""
    alt_foreign = refuse and (alt is None or all(foreign_names(x, names) for x in name_variants(alt) or [alt]))
    hits = []
    for av in name_variants(a):
        h = [_tier(av, [nv]) for n in names for nv in name_variants(n)]
        if {"token_subset", "surname_given"} & set(h) and (alt_foreign and foreign_names(av, names)
                                                         or name_conflicts(av, names)["other_surname"]):
            h = [x for x in h if x not in ("token_subset", "surname_given")]
        hits += h
    return next((tier for tier in ("exact", "token_subset", "surname_given", "fuzzy") if tier in hits), None)


def _subseq(x, y):
    it = iter(y)
    return all(t in it for t in x)


def _tier(a, names):
    if not a:
        return None
    patronymic = bool({"bin", "ibn", "bint"} & set(a))
    for n in names:
        if not n:
            continue
        if a == n:
            return "exact"
        if len(a) >= 2 and len(n) >= 2 and a[0] == n[0] and (_subseq(a, n) or _subseq(n, a)):
            return "token_subset"
        # same surname and compatible given names: identical, or one side an initial (avoids father/son, siblings)
        initials = (len(a) == len(n) and all(x == y or len(x) == 1 and x == y[0] or len(y) == 1 and y == x[0]
                                            for x, y in zip(a[:-1], n[:-1])))
        if not patronymic and a[-1] == n[-1] and len(a[-1]) >= 3 and len(a) >= 2 and len(n) >= 2 and initials:
            return "surname_given"
        if not patronymic and a[-1] == n[-1] and len(a[-1]) >= 3 and len(a) >= 2 and len(n) >= 2 and (
                a[0] == n[0] or (min(len(a[0]), len(n[0])) <= 2 and a[0][0] == n[0][0])) and (
                not [t for t in a[:-1] if len(t) > 2] or not [t for t in n[:-1] if len(t) > 2]
                or {t for t in a[:-1] if len(t) > 2} & {t for t in n[:-1] if len(t) > 2}):
            # explicit middle initials may not contradict the full name
            if len(a) == len(n) and any(len(x) == 1 and x != y[0] or len(y) == 1 and y != x[0]
                                        for x, y in zip(a[:-1], n[:-1])):
                continue
            return "surname_given"
    for n in names:
        roman = lambda x: [w for w in x if _ROMAN.fullmatch(w)]
        if n and not patronymic and roman(a) == roman(n) and ratio(" ".join(a), " ".join(n)) >= FUZZY_NAME:
            return "fuzzy"
    return None


# ---- candidate sets ----

def match(answer: str, candidates, names) -> Match:
    """Unique winner at the strongest tier among candidates, else ambiguous / none. Ties are judged on the unrefused
    tiers, so refusing one holder's hit never turns a tie into a winner; a surname alone resolves only when no other
    candidate is compatible. A placeholder answer matches only a candidate with exactly that name."""
    t, alt = clean_answer(answer), clean_answer(answer, swap=False)
    if is_placeholder(t):
        exact = [q for q in candidates if name_tier(t, names.get(q, []), alt) == "exact"]
        return Match(exact[0], "exact", "unique") if len(exact) == 1 else Match(None, None, "ambiguous" if exact else "none")
    raw_hits = {q: m for q in candidates if (m := name_tier(t, names.get(q, []), alt, refuse=False))}
    hits = {q: m for q in raw_hits if (m := name_tier(t, names.get(q, []), alt))}
    shorts = {q for q in candidates if short_name_match(t, names.get(q, []))}
    if shorts:
        possible = shorts | set(raw_hits)
        if len(possible) != 1:
            return Match(None, "unique_short", "ambiguous")
        q = next(iter(possible))
        if q not in shorts and q not in hits:
            return Match(None, None, "none")
        return Match(q, hits.get(q, "unique_short"), "unique")
    if not hits:
        return Match(None, None, "none")
    # an explicit abbreviated alias must not outrank another holder compatible with the same initials
    compatible = [q for q, m in raw_hits.items() if m != "fuzzy"]
    if len(compatible) > 1:
        return Match(None, min((raw_hits[q] for q in compatible), key=TIERS.index), "ambiguous")
    best = min(TIERS.index(m) for m in hits.values())
    win = sorted(q for q, m in hits.items() if TIERS.index(m) == best)
    if len(win) > 1:
        return Match(None, TIERS[best], "ambiguous")
    return Match(win[0], TIERS[best] if len(hits) == 1 else "tiered_" + TIERS[best], "unique")


def _near_token(x, y, threshold=0.8):
    """Identical, or a >=3-letter spelling variant within 2 letters of length (plurals, minor spelling)."""
    if x == y:
        return True
    if len(x) < 3 or len(y) < 3 or abs(len(x) - len(y)) > 2:
        return False
    return ratio(x, y) >= threshold


def _covering_near_token(x, y):
    """_near_token for a token that covers an answer token: a non-identical match also keeps the lengths comparable,
    at most one letter apart when the shorter token has fewer than 6 letters ("alte" does not cover "walter")."""
    if x == y:
        return True
    return _near_token(x, y) and (min(len(x), len(y)) >= 6 or abs(len(x) - len(y)) <= 1)


def _name_token_count(name_tokens):
    """Number of name tokens: particles, numbers, regnal numerals and one-letter initials dropped, two-letter name parts
    kept ("Oh Se-hoon" has three name tokens)."""
    return sum(1 for t in name_tokens if len(t) >= 2 and t not in NAME_PARTICLES and not t.isdigit()
               and not re.fullmatch(r"[ivx]+|\d+(st|nd|rd|th)", t))


def _given_contradicts(answer_tokens, names, surname, given):
    """True when the given name(s) an answer puts before the candidate's covered surname contradict the candidate. The
    candidate's given names are the other tokens of its own aliases that contain the surname ("James P. Leape" gives
    james, p). Not a contradiction: the answer also carries one of those given names ("Janez János Áder"), or every
    given token shares its initial with one of them ("John Áder" for János Áder, "Jim Leape" for James P. Leape). A
    given token with another initial names a different person ("Ivan Đukanović" is not Milo Đukanović), and so does
    any given token when the candidate has no such alias to compare with."""
    own = {x for n in names if any(_near_token(w, surname) for w in n)
           for x in n if x not in NAME_PARTICLES and not _near_token(x, surname)}
    if any(not _near_token(x, surname) and any(x == w or len(w) >= 3 and _near_token(x, w) for w in own)
           for x in answer_tokens):
        return False
    initials = {w[0] for w in own}
    return any(g[0] not in initials for g in given)


# generational and regnal suffixes: tokens that never name anyone on their own
_NAME_SUFFIXES = {"ii", "iii", "iv", "vi", "vii", "viii", "ix", "xi", "xii", "xiii", "xiv", "xv", "jr", "sr", "junior",
                  "senior"}


def _alias_names_someone(content):
    """False for an alias whose content tokens are only suffixes (James L. Holloway III has the alias "III"): it names
    nobody, so it neither covers an answer nor claims an answer's leftover token. An alias with a name token keeps its
    suffix as an ordinary token ("Henry VIII")."""
    return any(t not in _NAME_SUFFIXES for t in content)


def _covering_holder(answer_tokens, cand_names):
    """The one holder of a history all of whose content tokens (>= 3 letters, no particles) occur, near-matched and in
    order, in the answer; extra tokens are tolerated. A holder is refused when another holder's token claims a token its
    covering alias left over, or when its given-names-only alias is followed by a different surname. A covering alias
    must be proportionate to the answer: an alias without a name token (a regnal numeral "III", a number) covers
    nothing, an alias with one name token covers an answer with several only through an identical token, a fuzzy token
    match keeps comparable lengths, and an alias that covers through one content token never covers an answer adding a
    non-person head noun or a given name that contradicts the candidate."""
    def content_of(name_tokens):
        return [t for t in name_tokens if len(t) >= 3 and t not in NAME_PARTICLES]

    answer_names = _name_token_count(answer_tokens)

    def covered_positions(name_tokens):
        content = content_of(name_tokens)
        if not content or not _alias_names_someone(content):
            return None
        near = (lambda x, y: x == y) if _name_token_count(name_tokens) == 1 and answer_names >= 2 else _covering_near_token
        pos, used = 0, []
        for c in content:
            hit = next((i for i in range(pos, len(answer_tokens)) if near(c, answer_tokens[i])), None)
            if hit is None:
                return None
            used.append(hit)
            pos = hit + 1
        return used

    def leftover_claimed(q, used):
        leftover = [t for i, t in enumerate(answer_tokens) if i not in used]
        return bool(leftover) and any(_near_token(c, lt) for q2, names2 in cand_names.items() if q2 != q
                                      for n2 in names2 if _alias_names_someone(content_of(n2))
                                      for c in content_of(n2) for lt in leftover)

    winners = set()
    for q, names in cand_names.items():
        conflicts = name_conflicts(answer_tokens, names)
        if conflicts["other_surname"]:
            continue
        for n in names:
            content = content_of(n)
            if len(content) == 1 and (conflicts["head"] or conflicts["given"]
                                      and _given_contradicts(answer_tokens, names, content[0], conflicts["given"])):
                continue
            used = covered_positions(n)
            if used is not None and not leftover_claimed(q, used):
                winners.add(q)
                break
    return next(iter(winners)) if len(winners) == 1 else None


class Resolver:
    """Resolution of answers against the holders of one history, over one name table (results memoised)."""

    def __init__(self, names: dict[str, list[list[str]]]):
        self.names = names
        self._cache = {}
        self._exact_index = None

    def _exact_name_owners(self, tokens) -> set[str]:
        """Identities with `tokens` as an exact alias, under the name-variant normalisation of the exact tier."""
        if self._exact_index is None:
            self._exact_index = defaultdict(set)
            for q, aliases in self.names.items():
                for n in aliases or []:
                    for nv in name_variants(n):
                        self._exact_index[tuple(nv)].add(q)
        return set().union(*(self._exact_index.get(tuple(v), set()) for v in name_variants(tokens))) if tokens else set()

    def _without_subject(self, answer, subject, resolve) -> Resolution:
        """`resolve` of the answer with the question's subject masked. When that names nobody, the full answer counts
        only for a holder with a name token of its own beyond the subject's ("Enzo Ferrari" for the subject Ferrari)."""
        masked = mask_subject(answer, subject)
        if masked == answer:
            return resolve(answer)
        res = resolve(masked)
        if res.identity is None:
            full = resolve(answer)
            if full.identity is not None and self._person_evidence(full.identity, answer, subject):
                return full
        return res

    def _person_evidence(self, q, answer, subject) -> bool:
        subject_tokens = {w for s in ([subject] if isinstance(subject, str) else subject) for w in toks(s or "")}
        tokens = set(clean_answer(answer))
        return any(len(w) >= 2 and w in tokens and w not in subject_tokens and w not in NAME_PARTICLES
                   for n in self.names.get(q, []) for w in n)

    def resolve_in_history(self, answer: str, history_ids, first: Match | None = None, subject=None) -> Resolution:
        """Resolve an answer against only the holders of one history, in three steps: (1) `match`; (2) a strictly
        stronger tier wins among these few holders; (3) the holder whose content tokens the answer covers (spelling
        variants and renames), unless the answer is exactly the name of someone outside the history or a placeholder.
        A tie within the history stays unresolved. `first`: the step-1 result if known. `subject`: the question's
        subject string (or several), which endorses no holder."""
        if subject:
            return self._without_subject(answer, subject, lambda text: self.resolve_in_history(text, history_ids))
        cands = list(history_ids)
        key = (frozenset(cands), answer)
        if key in self._cache:
            return self._cache[key]
        local = {q: self.names.get(q, []) for q in cands}
        m = first if first is not None else match(answer, cands, local)
        if m.status == "unique":
            base = m.tier.replace("tiered_", "")
            result = Resolution(m.identity, "in-history-fuzzy" if base == "fuzzy" else "in-history-ambiguous")
        else:
            t, alt = clean_answer(answer), clean_answer(answer, swap=False)
            hits = {c: tier for c in cands if (tier := name_tier(t, local.get(c, []), alt))}
            if is_placeholder(t):
                hits = {c: tier for c, tier in hits.items() if tier == "exact"}
            result = None
            if hits:
                best = min(TIERS.index(x) for x in hits.values())
                win = sorted(c for c, x in hits.items() if TIERS.index(x) == best)
                if len(win) == 1:
                    result = Resolution(win[0], "in-history-fuzzy" if TIERS[best] == "fuzzy" else "in-history-ambiguous")
            if result is None:
                # a placeholder names nobody; an answer that is exactly someone else's name names that person
                if is_placeholder(t) or self._exact_name_owners(t) - set(cands):
                    result = Resolution(None, None)
                else:
                    q = _covering_holder(t, local)
                    result = Resolution(q, "in-history-fuzzy") if q else Resolution(None, None)
        self._cache[key] = result
        return result

    def resolve(self, answer: str, holders, strict_identity: str | None = None, lenient: bool = True,
                subject=None) -> Resolution:
        """Holder named by an answer: the exact-alias identity when it is a holder ("strict"), else (when `lenient`)
        lenient matching over the holders escalated to `resolve_in_history`. `subject`: as in `resolve_in_history`."""
        if strict_identity is not None and strict_identity in holders:
            return Resolution(strict_identity, "strict")
        if not lenient:
            return Resolution(None, None)
        return self._without_subject(answer, subject, lambda text: self._resolve_lenient(text, holders))

    def _resolve_lenient(self, answer, holders) -> Resolution:
        m = match(answer, holders, self.names)
        if m.status == "unique":
            return Resolution(m.identity, m.tier)
        r = self.resolve_in_history(answer, holders, first=m)
        if r.identity:
            return r
        return Resolution(None, "ambiguous" if m.status == "ambiguous" else None)
