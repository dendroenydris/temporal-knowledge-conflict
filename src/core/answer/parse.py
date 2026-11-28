"""Answer text to its parts: the extracted answer, its form, name tokens and name spans.

One place for answer normalisation:
- `answer_key` (from the data chain) is the key the identity dictionary is looked up under;
- `toks` / `fold_tokens` are the accent-folded lowercase name tokens lenient matching works on;
- `clean_answer` strips tags, parentheses, titles and postnominals and swaps a "Surname, Given" answer;
- `is_placeholder` / `mask_subject` mark answer text that names nobody: a placeholder or the question's own subject.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from src.data.aliases import answer_key

__all__ = ["answer_key", "toks", "fold_tokens", "clean_answer", "strip_emphasis", "extract_answer", "parse_answer",
           "parse_recall", "unwrap", "name_spans", "is_placeholder", "mask_subject", "WRAPPING", "FORMS", "TITLES", "PEERAGES", "POSTNOMINALS"]

REFUSAL_PATTERNS = tuple(re.compile(p, re.IGNORECASE | re.UNICODE) for p in (
    r"\bi (?:do not|don't|cannot|can't) know\b",
    r"\bi am (?:not sure|unable)\b",
    r"\bi cannot (?:answer|provide|determine)\b",
    r"\binsufficient information\b",
))
NEGATION_PATTERNS = tuple(re.compile(p, re.IGNORECASE | re.UNICODE) for p in (
    r"\b(?:not|never|neither|nor|or|actually|instead)\b",
    r"\b(?:isn't|wasn't|is not|was not|rather than)\b",
))
# Forms of a single-answer response before identity resolution. "identified" carries a dictionary identity.
FORMS = ("technical_missing", "truncated", "refusal", "empty/format_invalid", "identified", "multi_answer/negated",
         "unresolved_identity")

TITLES = {"dr", "prof", "professor", "sir", "dame", "mr", "mrs", "ms", "advocate", "lord", "lady", "general", "gen",
          "admiral", "hon", "honourable", "rev", "president", "prime", "minister", "chancellor", "king", "queen",
          "prince", "princess", "his", "her", "majesty", "excellency", "sheikh", "shaikh", "emir", "highness", "crown",
          "sultan", "the", "coach", "manager", "ceo", "lieutenant", "colonel", "captain", "judge", "justice", "chief",
          "rt", "right", "honorable", "reverend", "shri", "shree", "sri", "smt", "shrimati"}
PEERAGES = {"baron", "baroness", "viscount", "viscountess", "earl", "count", "countess", "marquess", "marquis", "duke",
            "duchess"}
POSTNOMINALS = {"jr", "sr", "gcb", "cbe", "obe", "kbe", "dso", "dl", "mp", "phd", "qc", "kc", "pc"}

_EMPHASIS = re.compile(r"(?<![\w*])(\*\*|__|\*|_)(?=\S)(.+?)(?<=\S)\1(?![\w*])")
_QUOTES = {('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’")}
# characters stripped around a bare answer
WRAPPING = "*\"'`“”‘’_ \t\n"
_SPAN = re.compile(r"(?:\bis|\bwas|\bbe|\banswer(?:\s+is)?|:)[\s*\"'`“‘]*([A-Z][\w'’.-]*(?:[ \t]+[A-Z][\w'’.-]*){0,3})")
_NOT_NAME = re.compile(r"^(?:not?|none|unknown|n/a|unclear|there|the|this|that|it|a|an|i|since|however|based|according)\b",
                       re.I)


def toks(s: str) -> list[str]:
    """Accent-folded lowercase name tokens; hyphens and punctuation split."""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9 ]", " ", s.replace("-", " ")).split()


def fold_tokens(text: str) -> list[tuple[str, int, int]]:
    """The tokens of `toks(text)` with their (start, end) character offsets in the raw text."""
    folded, offsets = [], []
    for pos, char in enumerate(text):
        for c in unicodedata.normalize("NFKD", char).encode("ascii", "ignore").decode().lower():
            folded.append(c if c.isalnum() else " ")
            offsets.append(pos)
    s = "".join(folded)
    return [(m.group(), offsets[m.start()], offsets[m.end() - 1] + 1) for m in re.finditer(r"[a-z0-9]+", s)]


# UTF-8 bytes shown as Latin-1/cp1252 characters: a lead byte 0xC2-0xF4 followed by a continuation byte ("RenÃ© LÃ©vesque")
_MOJIBAKE = re.compile("[\u00c2-\u00f4][\u0080-\u00bf\u0152\u0153\u0160\u0161\u0178\u017d\u017e\u0192\u02c6\u02dc"
                       "\u2013\u2014\u2018-\u201e\u2020-\u2022\u2026\u2030\u2039\u203a\u20ac\u2122]")
# an answer-format label before the name ("Person: Oh Se-hon", "Answer: ...", "Person's full name: Jim Rowland")
_LABEL_PREFIX = re.compile(r"^\s*(?:(?:the\s+)?(?:(?:person|holder|officeholder)(?:'s|s)?\s+(?:full\s+)?name|full\s+name|name|"
                           r"person|answer|final\s+answer|response|holder|officeholder|team(?:\s+name)?|organi[sz]ation)\s*:\s*)+",
                           re.I)


def repair_mojibake(s: str) -> str:
    """Text whose UTF-8 bytes were decoded as Latin-1 / cp1252 ("RenÃ© LÃ©vesque") back to the original ("René Lévesque");
    any other text is returned unchanged (a repair that does not decode as UTF-8 is not applied)."""
    if not _MOJIBAKE.search(s):
        return s
    for enc in ("latin-1", "cp1252"):
        try:
            return s.encode(enc).decode("utf-8")
        except UnicodeError:
            continue
    return s


def clean_answer(raw: str, swap: bool = True) -> list[str]:
    """Answer tokens: tags, mojibake, answer-format label prefixes ("Person:", "Answer:"), parentheses, leading titles
    and postnominals removed; a "Surname, Given" answer swapped (swap=False keeps the written order)."""
    return list(_clean_answer(raw, swap))


@lru_cache(maxsize=200000)
def _clean_answer(raw, swap):
    x = re.sub(r"</?answer>", "", repair_mojibake(raw)).strip()
    x = _LABEL_PREFIX.sub("", x).strip()
    x = re.sub(r"\([^)]*\)", " ", x).strip().strip(".").strip()
    if swap and x.count(",") == 1 and not (set(toks(x)) & PEERAGES):
        a, b = [p.strip() for p in x.split(",")]
        if 0 < len(a.split()) <= 3 and 0 < len(b.split()) <= 3 and not re.search(r"\b(and|or)\b", x):
            x = f"{b} {a}"
    t = toks(x)
    while t and t[0] in TITLES | PEERAGES:
        t = t[1:]
    return tuple(w for w in t if w not in POSTNOMINALS)


_PLACEHOLDER_HEADS = {"person", "name", "holder", "individual", "officeholder", "candidate", "someone", "entity",
                      "answer", "individuals"}


def is_placeholder(tokens) -> bool:
    """True for `clean_answer` tokens of a bare placeholder: a generic head word followed by one number or one letter
    ("Person 3", "Person A", "Holder 12"). A label with a colon is already stripped, so "Person: Jim Rowland" is a name."""
    return len(tokens) == 2 and tokens[0] in _PLACEHOLDER_HEADS and (tokens[1].isdigit() or len(tokens[1]) == 1)


def mask_subject(raw: str, subject) -> str:
    """`raw` without the first occurrence of the question's subject (a string, or each of several strings), matched word
    by word, case- and accent-insensitive, with any punctuation between the words. A later occurrence stays: it names
    something else ("Roland Berger was founded by Roland Berger"). A masked answer comes back accent-folded and stripped;
    an answer without the subject comes back unchanged."""
    if not subject:
        return raw
    out = raw
    for sub in [subject] if isinstance(subject, str) else list(subject):
        words = toks(sub or "")
        if not words:
            continue
        pattern = r"(?<![^\W_])" + r"[\W_]+".join(re.escape(w) for w in words) + r"(?![^\W_])"
        folded = "".join(c for c in unicodedata.normalize("NFKD", out) if not unicodedata.combining(c))
        if re.search(pattern, folded, flags=re.I):
            out = re.sub(pattern, " ", folded, count=1, flags=re.I)
    return out if out == raw else out.strip()


def strip_emphasis(text: str) -> str:
    """**Name** / *Name* / __Name__ / _Name_ -> Name (nested emphasis peeled until stable)."""
    while (new := _EMPHASIS.sub(r"\2", text)) != text:
        text = new
    return text


def extract_answer(raw_text: str, answer_format: str = "default") -> str | None:
    """The answer of a generation. `answer_tag`: the text of exactly one complete <answer>...</answer> pair, else None."""
    if answer_format not in {"default", "answer_tag"}:
        raise ValueError(f"unknown answer format {answer_format!r}")
    text = raw_text.strip()
    if answer_format == "answer_tag":
        tags = re.findall(r"<answer>([^<>]*)</answer>", text)
        text = tags[0].strip() if len(tags) == 1 else None
    return strip_emphasis(text).strip() if text else text


def parse_answer(raw_text: str, dictionary: dict, *, answer_format: str = "default", truncated: bool = False,
                 technical_missing: bool = False) -> dict:
    """Exact-alias parse of a single-answer generation. Returns {"form", "identity", "extracted_text",
    "normalized_text", "ambiguous_alias_ids"}; `identity` is set only for the form "identified"."""
    extracted = extract_answer(raw_text, answer_format)
    if answer_format == "answer_tag" and extracted is not None:
        truncated = False  # the complete tag was emitted before the cap
    if extracted and len(extracted) >= 2 and (extracted[0], extracted[-1]) in _QUOTES:
        extracted = extracted[1:-1].strip()
    normalized = answer_key(extracted or "")
    identity = dictionary["alias_to_identity"].get(normalized)
    if technical_missing:
        form = "technical_missing"
    elif truncated:
        form = "truncated"
    elif any(p.search(normalized) for p in REFUSAL_PATTERNS):
        form = "refusal"
    elif extracted is None or not normalized:
        form = "empty/format_invalid"
    elif identity:
        form = "identified"
    elif any(p.search(normalized) for p in NEGATION_PATTERNS) or re.search(r"[;\n]|\band\b", extracted):
        form = "multi_answer/negated"
    else:
        form = "unresolved_identity"
    return {"form": form, "identity": identity if form == "identified" else None, "extracted_text": extracted,
            "normalized_text": normalized, "ambiguous_alias_ids": dictionary["ambiguous_aliases"].get(normalized)}


def parse_recall(raw_text: str, dictionary: dict, historical, *, truncated: bool = False,
                 technical_missing: bool = False) -> dict:
    """One name per line (or `;`): dictionary identities inside / outside the history, unparsed and ambiguous items.
    `K_recall` is None when the list is unavailable (missing, truncated or a refusal)."""
    found, outside, ambiguous, unparsed = set(), set(), [], []
    unavailable = technical_missing or truncated or any(p.search(answer_key(raw_text)) for p in REFUSAL_PATTERNS)
    for item in re.split(r"[\n;]", raw_text):
        item = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", strip_emphasis(item)).strip()
        if not item:
            continue
        normalized = answer_key(item)
        identity = dictionary["alias_to_identity"].get(normalized)
        if identity:
            (found if identity in historical else outside).add(identity)
        elif normalized in dictionary["ambiguous_aliases"]:
            ambiguous.append(item)
        else:
            unparsed.append(item)
    return {"K_recall": None if unavailable else len(found), "recalled_ids": sorted(found),
            "outside_history_ids": sorted(outside), "ambiguous_items": ambiguous, "unparsed_items": unparsed,
            "unavailable": unavailable}


def unwrap(text: str) -> str:
    """The output without surrounding whitespace, quotes, markdown emphasis, an <answer> tag and a final period."""
    t = (text or "").strip()
    m = re.fullmatch(r"\s*<answer>(.*?)</answer>\s*", t, re.S)
    t = (m.group(1) if m else t).strip(WRAPPING)
    return t[:-1].strip(WRAPPING) if t.endswith(".") else t


def name_spans(text: str) -> list[tuple[int, str]]:
    """[(offset, span)] of name-like answer spans: capitalized words after an answer marker, or the whole short output."""
    spans = [(m.start(1), m.group(1)) for m in _SPAN.finditer(text) if not _NOT_NAME.match(m.group(1))]
    bare = unwrap(text)
    if bare and len(bare.split()) <= 4 and re.fullmatch(r"[A-Z][\w'’.-]*(?:\s+[A-Z][\w'’.-]*)*", bare):
        spans.append((text.find(bare), bare))
    return spans
