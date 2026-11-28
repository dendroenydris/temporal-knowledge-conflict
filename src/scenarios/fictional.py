"""Fictional holder names and organizations for synthetic record tasks (no real-world referent)."""
from __future__ import annotations

FIRST = ("Mira Leto Navi Kest Orin Elva Daro Sela Tavi Runa Aven Neri Ivo Mara Nola Vero Luma Soren Elin Toma "
         "Kaia Bren Ilsa Joren Tamsin Odile Pavo Rhea Silas Ulla").split()
LAST = ("Vale Reed Moss Lake Pine Hill Brook Stone Field Wood North West Ash Birch Oak Snow Rain Cove Bay Dawn "
        "Marsh Thorn Ford Glen Heath Crane Frost Ridge Shaw Wren").split()
ORG_SUFFIX = ["Council", "Institute", "Foundation", "Society", "Agency", "Union", "Guild", "Assembly"]

_ONSET = ["b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "br", "dr", "gr", "kr", "tr", "st"]
_VOWEL = ["a", "e", "i", "o", "u"]
_CODA = ["", "", "n", "r", "l", "s", "k"]


def word(rng, syllables: int, onset=_ONSET, vowel=_VOWEL, coda=_CODA) -> str:
    """A pronounceable made-up word of `syllables` syllables, capitalised."""
    return "".join(rng.choice(onset) + rng.choice(vowel) + rng.choice(coda) for _ in range(syllables)).capitalize()


def organization(rng) -> str:
    return f"{word(rng, 2)} {rng.choice(ORG_SUFFIX)}"


def holder_names(rng, n: int) -> list[str]:
    """n full names with pairwise-distinct first and last names."""
    return [f"{a} {b}" for a, b in zip(rng.sample(FIRST, n), rng.sample(LAST, n))]


def organizations(rng, n: int) -> list[str]:
    names = {}
    while len(names) < n:
        names[organization(rng)] = None
    return list(names)


def token_count(tokenizer, s: str) -> int:
    """Tokens of s as the next word of a record line (" s")."""
    return len(tokenizer(" " + s, add_special_tokens=False)["input_ids"])


def drawn_names(rng, tokenizer, k: int, tokens: int = 4, *, tries: int = 20000, what: str = "four-token name") -> list[str]:
    """k distinct made-up names with `tokens` tokens."""
    from src.utils.draws import draw
    out = []
    for _ in range(k):
        out.append(draw(lambda: f"{word(rng, 2)} {word(rng, rng.choice([2, 3]))}",
                        lambda nm: token_count(tokenizer, nm) == tokens and nm not in out, tries=tries, what=what))
    return out


def chat_offsets(lm, text, *, unique=False) -> tuple[list[int], list[tuple[int, int]], int]:
    """Input ids, character offsets, and the start of the user text in the rendered prompt."""
    ids = list(lm.tokenize(text).input_ids)
    rendered = lm.render_chat(text)
    if unique and rendered.count(text) != 1:
        raise ValueError("nonunique chat body")
    offsets = lm.tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    return ids, [tuple(o) for o in offsets], rendered.index(text)


def tokens_in(offsets, lo: int, hi: int) -> list[int]:
    return [i for i, (a, b) in enumerate(offsets) if b > a and a < hi and b > lo]


def same_outside(a, b, allowed) -> bool:
    """Equal lengths and identical token ids outside `allowed` positions."""
    skip = set(allowed)
    return len(a) == len(b) and all(x == y for i, (x, y) in enumerate(zip(a, b)) if i not in skip)
