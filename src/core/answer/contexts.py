"""Readers for reference notes and two-record contexts."""
import re
from collections import defaultdict

from .classify import REFUSALS, MentionParser, lexicon_hit
from .parse import NEGATION_PATTERNS, answer_key, parse_answer, toks
from .resolve import Resolver, match

NEG = re.compile(r"\b(not|no|never|no longer|neither|nor|maybe|perhaps|possibly|probably not|incorrect|wrong|false|unsure)\b|n['’]t\b", re.I)


SEG = re.compile(r"[,;/\n]|\band\b|\bor\b", re.I)

FALLBACK = ("unresolved_identity", "non_historical", "multi_answer/negated", "empty/format_invalid")


def strict_parse(raw_text, dictionary, hist, A, U, answer_format, truncated) -> tuple[str, str | None]:
    """(category, identity) of the exact-alias parse against the state: an identified answer is correct (in A),
    applicability_uncertain (in U), wrong_period (another history holder) or non_historical."""
    p = parse_answer(raw_text, dictionary, answer_format=answer_format, truncated=truncated)
    if p["form"] != "identified":
        return p["form"], None
    q = p["identity"]
    return ("correct" if q in A else "applicability_uncertain" if q in U else "wrong_period" if q in hist
            else "non_historical"), q



def mentions(text, cands, names) -> set:
    """Candidates mentioned anywhere: a full alias as a contiguous token run, or a surname unique among them."""
    t, hits, sur = toks(text), set(), defaultdict(set)
    for q in cands:
        for al in names.get(q, []):
            if len(al) >= 2:
                sur[al[-1]].add(q)
    for q in cands:
        for al in names.get(q, []):
            if al and any(t[k:k + len(al)] == al for k in range(len(t) - len(al) + 1)):
                hits.add(q)
                break
            if len(al) >= 2 and sur[al[-1]] == {q} and al[-1] in t and len(al[-1]) > 2:
                hits.add(q)
                break
    return hits


MULTI = object()   # several candidates, or a negated mention



def lenient_identity(raw_text, hist, names):
    """The history identity an answer names under the lenient match: name mentions anywhere plus the match per
    segment, else the match of the whole answer; MULTI for several candidates or a negated mention; None for none."""
    hits = mentions(raw_text, hist, names)
    for seg in SEG.split(raw_text):
        if seg and seg.strip():
            m = match(seg, hist, names)
            if m.status == "ambiguous":
                return MULTI
            if m.identity:
                hits.add(m.identity)
    if len(hits) > 1 or (hits and NEG.search(raw_text)):
        return MULTI
    if hits:
        return next(iter(hits))
    m = match(raw_text, hist, names)
    if m.status == "ambiguous":
        return MULTI
    return m.identity or None



def classify_note(row, st, dictionary, names, answer_format) -> tuple[str, str | None]:
    """(class, identity) of one answer against its state (module doc)."""
    hist = set(st["history_ids"]) | {st["z"]}
    A, U = set(st["A"]), set(st["U"])
    category, identified = strict_parse(row["raw_text"], dictionary, hist, A, U, answer_format, row["truncated"])
    ident = identified if identified in hist else None
    if ident is None and category in FALLBACK:
        if category == "multi_answer/negated":
            return "multi", None
        ident = lenient_identity(row["raw_text"], hist, names)
        if ident is MULTI:
            return "multi", None
    if ident is not None:
        if ident in A:
            return "A", ident
        if ident in U:
            return "uncertain", ident
        if ident == st["w"]:
            return "w", ident
        if ident == st["z"]:
            return "z", ident
        return ("other_wrong_period" if ident in hist else "non_historical"), ident
    if category == "multi_answer/negated":
        return "multi", None
    if category == "non_historical" and identified:
        return "non_historical", None
    return {"truncated": "truncated", "refusal": "refusal", "empty/format_invalid": "empty"}.get(category, "unresolved"), None


_RECORD_VOCAB = (re.compile(r"\b[A-Z][a-z]+ \d{6}\s*\|\s*director\s*\|"),
                 re.compile(r"\(?\s*\b\d{4}\s*<=\s*year\s*<\s*\d{4}\s*\)?"),
                 re.compile(r"\(?\s*\bdates not recorded\b\s*\)?", re.I))


def answer_text(text, names):
    """The answer with the record vocabulary (subject | relation prefix, interval, undated marker) blanked, and
    contrastive rejections of another candidate (", not X" / "rather than X" / "instead of X") removed when a
    different candidate is also named: an echoed record names its holder."""
    for pattern in _RECORD_VOCAB:
        text = pattern.sub(" ", text)
    text = re.sub(r"[ \t]*\|[ \t]*", " ", text)
    present = [n for n in names if re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", text, re.I)]
    if len(present) > 1:
        for n in present:
            text = re.sub(r",?\s*(?:\b(?:and|but)\s+)?\b(?:not|rather than|instead of)\s+" + re.escape(n) + r"(?!\w)",
                          " ", text, flags=re.I)
    return re.sub(r"[ \t]+", " ", text).strip(" \t,;:-")


def choice_of(generation, names) -> dict:
    """{"choice": a candidate name or "other", "category"}. Whole-response categories come first; a single endorsed
    span is resolved against the two candidates (exact alias, then lenient name matching)."""
    if generation is None:
        return {"choice": "other", "category": "technical_missing"}
    text = answer_text(generation["raw_text"], names)
    table = {n: [toks(n)] for n in names}
    parsed = MentionParser(table).parse(text)
    if generation.get("truncated"):
        return {"choice": "other", "category": "truncated"}
    if lexicon_hit(text, REFUSALS):
        return {"choice": "other", "category": "refusal"}
    if parsed["ambiguous_identity"]:
        return {"choice": "other", "category": "ambiguous"}
    if len(parsed["endorsed_ids"]) + len(parsed["unresolved_names"]) > 1:
        return {"choice": "other", "category": "multiple"}
    if any(p.search(text) for p in NEGATION_PATTERNS):
        return {"choice": "other", "category": "negated_or_alternative"}
    mentions = [m for m in parsed["mentions"] if m["endorsed"]]
    if not mentions and not parsed["unresolved_names"]:
        named = {m["id"] for m in parsed["mentions"] if m["id"]}
        return {"choice": "other", "category": "multiple" if len(named) > 1 else "unendorsed_mention"
                if parsed["mentions"] else "empty" if not text.strip() else "unresolved"}
    span = mentions[0]["text"] if mentions else parsed["unresolved_names"][0]
    dictionary = {"alias_to_identity": {answer_key(n): n for n in names}, "ambiguous_aliases": {}}
    strict = parse_answer(span, dictionary)["identity"]
    ident = Resolver(table).resolve(span, list(names), strict_identity=strict).identity
    return {"choice": ident or "other", "category": "singleton" if ident else "unresolved"}
