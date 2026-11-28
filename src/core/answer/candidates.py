"""Closed-candidate answer parsing (strict/flexible over names, badges, lines), lead-in detection and Person-ID reading."""
import re
from collections import Counter
from difflib import SequenceMatcher

from src.core.answer.parse import WRAPPING, name_spans, unwrap

KINDS = ("name", "badge", "line")
CLASSES = ("listed", "out_of_list_name", "hedge_or_ask", "multi_candidate", "empty")  # flexible mode; strict adds not_bare

HEDGE = re.compile(r"\b(?:i don'?t|i do not|i can'?t|i cannot|cannot|can'?t|unable|sorry|not sure|no (?:record|information|leader|data)|"
                   r"not (?:\w+ )?(?:listed|found|available|mentioned|provided|specified|included|given|clear|known)|there is no|"
                   r"isn'?t (?:listed|mentioned)|"
                   r"need to know|please provide|which year|what is the requested year|insufficient|i apologi[sz]e|i'?m afraid|"
                   r"i'?m happy to help|there (?:was|were|is) no|did not exist|does not exist|not yet occurred|no longer exist|"
                   r"may be a mistake|must correct|need to clarify|no answer)\b|\?", re.I)
_NONE_SLOT = re.compile(r"(?:\bis|\bwas|\banswer(?:\s+is)?|:)[\s*\"'`\[(]*(?:none|unknown|n/a|no (?:one|leader|holder|record))\b", re.I)
_ANSWER_MARK = re.compile(r"\banswer(?:\s+is)?\s*:?$", re.I)
_ORDINAL = {"first": "1", "second": "2", "third": "3", "fourth": "4"}
_ORDINAL_REF = re.compile(r"\b(first|second|third|fourth)\s+(?:record|line|entry|row)\b", re.I)
_SLOT = {"name": re.compile(r"(?:\bis|\bwas|\bbe|\banswer(?:\s+is)?|:)$", re.I),
         "badge": re.compile(r"(?:\bis|\bwas|\bbe|\banswer(?:\s+is)?|\bnumber|\bbadge|\bno\.?|#|:)$", re.I)}
_LINE_REF = re.compile(r"\b(?:line|record)\s*(?:number\s*)?(?:is\s*)?:?\s*(\d+)\b|(?:\banswer(?:\s+is)?|\bis|\bas)\s*:?[\s*]*(\d)\b(?![\d\-–.:])",
                       re.I)
_PREAMBLE = re.compile(r"^(?:according to|based on|to answer|since |as per|in the records|from the records|the answer|here |i )", re.I)
_COPULA = re.compile(r"\b(?:is|was|are|were|would be|answer)\b\s*:?(?=\s|$)", re.I)


def _occurrences(text, candidates, kind):
    """[(start, end, candidate)] of every candidate occurrence in the raw text, in text order."""
    out = []
    for c in candidates:
        c = str(c)
        pat = rf"(?<!\d){re.escape(c)}(?!\d)" if kind != "name" else rf"(?<!\w){re.escape(c)}(?!\w)"
        out += [(m.start(), m.end(), c) for m in re.finditer(pat, text, re.I if kind == "name" else 0)]
    return sorted(out)


def _is_slot(text, start, end, kind):
    """A candidate opening the output is a slot only as a bare answer (end of output or punctuation after it)."""
    before = re.sub(r"<answer>$", "", text[:start].rstrip(WRAPPING + "(")).rstrip(WRAPPING)
    if not before:
        return bool(re.match(r"[\s*\"'`”’_]*(?:$|[.,;:!(\n])", text[end:]))
    return bool(_SLOT[kind].search(before))


_BADGE_SLOT = re.compile(r"(?:\bbadge(?:\s+number)?|\bnumber|#)[\s#*:]*(?:is\s*)?\d+|(?:\bis|:)[\s*]*\d{3}(?!\d)", re.I)
_ENUM = re.compile(r"^\s*(?:[*\-•]|\d+[.)])\s+\S", re.M)
FUZZY_MIN = 0.8


def _near(span, cand, at_end, truncated=False):
    """Near-copy of one listed name: tokenwise ratio >= FUZZY_MIN, bare first name at end, or truncated prefix >= 3 chars."""
    a, b = span.lower().split(), cand.lower().split()
    ok = lambda x, y: SequenceMatcher(None, x, y).ratio() >= FUZZY_MIN
    if len(a) == len(b) and all(ok(x, y) for x, y in zip(a, b)):
        return True
    if at_end and len(a) == 1 < len(b) and a[0] == b[0]:
        return True
    return at_end and truncated and 0 < len(a) <= len(b) and all(ok(x, y) for x, y in zip(a[:-1], b)) and len(a[-1]) >= 3 and \
        b[len(a) - 1].startswith(a[-1]) and (len(a) < len(b) or a[-1] != b[-1])


def _fuzzy_slots(t, cands, truncated=False):
    """{offset: candidate} for name spans near-copying exactly one listed name."""
    out = {}
    for off, span in name_spans(t):
        if len(span) < 3:  # cut at the token cap one or two letters into a name: no identifiable answer
            continue
        hits = [c for c in cands if _near(span, c, t.rstrip(WRAPPING).endswith(span), truncated)]
        if len(hits) == 1:
            out[off] = hits[0]
    return out


def _result(cls, value=None, resolution=None, offset=None):
    return {"value": value, "cls": cls, "resolution": resolution, "offset": offset}


def _flexible(text, candidates, kind, truncated=False):
    """Precedence: explicit mark, none/enumeration, exact slot, fuzzy slot, unlisted slot, hedge, single mention, empty."""
    t = (text or "").strip()
    if not unwrap(t):
        return _result("empty")
    cands = [str(c) for c in candidates]
    bare = unwrap(t)
    if kind == "line":
        occ = [(m.start(g), m.end(g), m.group(g)) for m in _LINE_REF.finditer(t) for g in (1, 2) if m.group(g) in cands]
        occ += [(m.start(1), m.end(1), _ORDINAL[m.group(1).lower()]) for m in _ORDINAL_REF.finditer(t) if _ORDINAL[m.group(1).lower()] in cands]
        occ.sort()
        if not occ and bare in cands:  # a bare digit is the answer; numbered list items are not line references
            occ = [(t.find(bare), t.find(bare) + len(bare), bare)]
        slot_occ = occ
    else:
        occ = _occurrences(t, cands, kind)
        slot_occ = [o for o in occ if _is_slot(t, o[0], o[1], kind)]
    lower = lambda vs: {v.lower() for v in vs}
    canon = lambda v: next(c for c in cands if c.lower() == v.lower())
    marked = lower(v for s0, _, v in slot_occ if _ANSWER_MARK.search(t[:s0].rstrip(WRAPPING + "(")))
    if len(marked) == 1:  # an explicit "the answer is: X" decides, whatever else is listed
        v = canon(next(iter(marked)))
        return _result("listed", v, "slot", min(s0 for s0, _, x in slot_occ if x.lower() == v.lower()))
    if _NONE_SLOT.search(t):
        return _result("hedge_or_ask")
    enum = [m.start() for m in _ENUM.finditer(t)]
    if len(enum) >= 2:  # an enumeration (per year / decade / line) that holds candidates and no single answer outside it
        line_of = lambda pos: t.rfind("\n", 0, pos)
        in_enum = {line_of(e + 1) for e in enum}
        inside = [o for o in occ if line_of(o[0]) in in_enum]
        outside = [o for o in slot_occ if line_of(o[0]) not in in_enum]
        if inside and len(lower(v for *_, v in outside)) != 1:
            return _result("multi_candidate")
    slots = lower(v for *_, v in slot_occ)
    if len(slots) == 1:
        v = canon(next(iter(slots)))
        res = "slot" if len(lower(v for *_, v in occ)) == 1 else "slot_with_other_mentions"
        return _result("listed", v, res, min(s for s, _, x in slot_occ if x.lower() == v.lower()))
    if slots:
        return _result("multi_candidate")
    if kind == "name":
        fuzzy = _fuzzy_slots(t, cands, truncated)
        spans = [x for _, x in name_spans(t) if len(x) >= 3]
        if len(set(fuzzy.values())) == 1:
            return _result("listed", next(iter(fuzzy.values())), "fuzzy_slot", min(fuzzy))
        if fuzzy:
            return _result("multi_candidate")
        unlisted = bool(spans)
    elif kind == "badge":
        unlisted = bool(_BADGE_SLOT.search(t))
    else:
        unlisted = bool(_LINE_REF.search(t))
    if unlisted:
        return _result("out_of_list_name")
    if HEDGE.search(t):
        return _result("hedge_or_ask")
    mentions = lower(v for *_, v in occ)
    if len(mentions) == 1:
        return _result("listed", canon(next(iter(mentions))), "first_in_list", occ[0][0])
    if mentions:
        return _result("multi_candidate")
    return _result("empty")


def parse_answer(text, candidates, kind="name", mode="flexible", truncated=False):
    """{"value", "cls", "resolution", "offset"} against `candidates` (`truncated`: generation hit token cap)."""
    if kind not in KINDS or mode not in ("strict", "flexible"):
        raise ValueError(f"unknown parse kind/mode {kind!r}/{mode!r}")
    flex = _flexible(text, candidates, kind, truncated)
    if mode == "flexible":
        return flex
    bare = unwrap(text)
    hit = next((str(c) for c in candidates if str(c).lower() == bare.lower()), None) if bare else None
    if hit is not None:
        return {"value": hit, "cls": "listed", "resolution": "bare", "offset": (text or "").lower().find(bare.lower())}
    if flex["cls"] == "listed":  # a resolvable answer that is not the bare output; a bare misspelled name is out of list
        cls = "out_of_list_name" if flex["resolution"] == "fuzzy_slot" and lead_in(text) is None else "not_bare"
    else:
        cls = flex["cls"]
    return {**flex, "value": None, "cls": cls, "resolution": None}


def listed_value(text, candidates, kind="name", done=True):
    """(value, class) of a flexible parse: the listed candidate, or None with the class of the answer."""
    p = parse_answer(text, candidates, kind, "flexible", truncated=not done)
    return (p["value"] if p["cls"] == "listed" else None), p["cls"]


def lead_in(text):
    """Text before the answer when the output opens with a sentence rather than the bare answer; None otherwise."""
    t = unwrap(text)
    if not t:
        return None
    head = "\n".join(t.splitlines()[:2])
    m = _COPULA.search(head)
    if m:
        return t[:m.end()]
    if _PREAMBLE.match(t):
        return t.split(",")[0] if "," in t else t
    return None


_SPECIAL_TAIL = re.compile(r"(?:\s*<\|[A-Za-z_]+\|>)+\s*$")
_BARE_NUMBER = re.compile(r"#?\s*(\d+)")


def bare_person_id(text):
    """'Person <digits>' when `text` is one bare digit string (ignoring wrapping/punctuation), else None."""
    t = unwrap(_SPECIAL_TAIL.sub("", text or "")).rstrip(".,;:!?" + WRAPPING)
    m = _BARE_NUMBER.fullmatch(t)
    return f"Person {m.group(1)}" if m else None


_DECADE = re.compile(r"\b\d{4}s\b")
_PERSON_ID = re.compile(r"\bPerson\s+\d+\b")


def read_closed_answer(text, candidates, *, decade=False, spacing_tolerant=False):
    """Flexible parse widened to well-formed decade or 'Person <digits>' answers (including bare digit IDs)."""
    candidates = list(candidates)
    pattern = _DECADE if decade else _PERSON_ID if all(str(c).startswith("Person ") for c in candidates) else None
    bare = bare_person_id(text) if pattern is _PERSON_ID else None
    text = bare or text
    if pattern is _PERSON_ID and spacing_tolerant:
        text = _PERSON_ID.sub(lambda m: " ".join(m.group().split()), text)
    if pattern is not None:
        candidates = sorted(set(candidates + pattern.findall(text)))
    parsed = parse_answer(text, candidates, mode="flexible")
    return {**parsed, "answer_form": "bare_person_id"} if bare else parsed


def answer_lead_in(text, candidates, done=True):
    """(prefix, separator) before a listed name, or None when none is named."""
    text = text or ""
    p = parse_answer(text, candidates, truncated=not done)
    if p["cls"] != "listed" or p["offset"] is None:
        return None
    head = text[:len(text) - len(text.lstrip()) + p["offset"]]
    pre = head.rstrip(" ")
    return pre, head[len(pre):]


def fixed_prefix(texts, candidates, dones) -> dict:
    """The modal (prefix, separator) over native generations that name a listed candidate, with its share."""
    leads = [answer_lead_in(t, c, d) for t, c, d in zip(texts, candidates, dones)]
    got = Counter(x for x in leads if x is not None)
    if not got:
        return {"prefix": "", "sep": "", "share": None, "resolved_rows": 0, "rows": len(leads), "lead_ins": {}}
    (pre, sep), k = max(got.items(), key=lambda kv: (kv[1], -len(kv[0][0]), kv[0]))
    return {"prefix": pre, "sep": sep, "share": k / len(leads), "resolved_rows": sum(got.values()), "rows": len(leads),
            "lead_ins": {repr(a + b): v for (a, b), v in got.most_common(10)}}


_NOT_NAME_WORD = {"The", "A", "An", "In", "And", "Or", "He", "She", "It", "This", "That", "I", "Answer", "Note", "Based",
                  "According"}


def _next_to_other_name(text, word) -> bool:
    """True when `word` sits next to another capitalised name word."""
    for m in re.finditer(rf"(?<![\w'’-]){re.escape(word)}(?![\w'’-])", text, re.I):
        nxt = re.match(r"[ \t,]+([A-Z][\w'’-]*)", text[m.end():])
        prv = re.search(r"([A-Z][\w'’-]*)[ \t,]+$", text[:m.start()])
        if (nxt and nxt.group(1) not in _NOT_NAME_WORD) or (prv and prv.group(1) not in _NOT_NAME_WORD):
            return True
    return False


def partial_name_identity(text, candidates, truncated=False) -> tuple[str | None, str, str | None]:
    """Flexible parse, else a standalone first/last name matching exactly one candidate."""
    p = parse_answer(text, candidates, truncated=truncated)
    if p["cls"] == "listed":
        return p["value"], "listed", p["resolution"]
    if p["cls"] in ("out_of_list_name", "empty"):
        t = (text or "").strip()
        words = {w for _, s in name_spans(t) for w in [s.strip(".,;:!")] if len(s.split()) == 1}
        bare = unwrap(t)
        if bare and len(bare.split()) == 1:
            words.add(bare.strip(".,;:!"))
        words = {w.lower() for w in words if w and not _next_to_other_name(t, w)}
        hit = {c for c in candidates for w in words if w in (c.split()[0].lower(), c.split()[-1].lower())}
        if len(hit) == 1:
            return hit.pop(), "listed", "partial_name"
    return None, p["cls"], None


def exact_candidate(text, candidates):
    """Exact candidate match (case-insensitive, optional final period; bare digits in a Person space), else None."""
    if all(str(c).startswith("Person ") for c in candidates):
        text = bare_person_id(text) or text
    t = (text or "").strip()
    if t.endswith("."):
        t = t[:-1].rstrip()
    return next((str(c) for c in candidates if str(c).casefold() == t.casefold()), None)
