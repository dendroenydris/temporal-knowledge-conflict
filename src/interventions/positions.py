"""Locate prompt token positions (placeholder, read, write, and route-cut spans) from tokenizer character offsets."""
from __future__ import annotations

from dataclasses import dataclass, field

from src.interventions.edges import EdgeBlock, PositionSet
from src.data.prompts import FORMS

READ_SPANS = ("to_prompt_end", "to_body_end", "body_plus_final")
CUT_QUERIES = {  # query sets a route cut can block, per question form
    "P0": ("subject", "between", "between_and_subject", "after_subject", "prompt_after_subject_but_final",
           "final_and_generated", "after_year"),
    "P1": ("after_year", "prompt_after_year_but_final", "final_and_generated", "subject"),
}


@dataclass(frozen=True)
class PromptPositions:
    """Absolute token positions of one prompt (placeholders S/Y/R/Z, read/block/write/between spans, and nonyear placebo)."""
    form: str
    input_ids: tuple[int, ...]
    subject: tuple[int, ...]
    year: tuple[int, ...]
    role: tuple[int, ...]
    reference: tuple[int, ...]
    read: tuple[int, ...]
    block: tuple[int, ...]
    write: tuple[int, ...]
    between: tuple[int, ...]
    nonyear: tuple[int, ...]
    read_span: str
    straddles: dict = field(default_factory=dict, compare=False)
    body_start: int = field(default=0, compare=False)   # first token of the question body (chat preamble excluded)

    @property
    def final(self) -> int:
        return len(self.input_ids) - 1

    @property
    def prompt_length(self) -> int:
        return len(self.input_ids)

    def named(self, name: str) -> PositionSet:
        """Position sets addressable by name in edge blocks (G = generated positions)."""
        G = PositionSet((), True)
        post = (self.between + self.subject + self.block) if self.form == "P0" else self.block
        fixed = {"Y": self.year, "B": self.between if self.form == "P0" else (), "S": self.subject,
                 "BS": (self.between if self.form == "P0" else ()) + self.subject, "NY": self.nonyear}
        if name in fixed:
            return PositionSet(tuple(fixed[name]))
        if name == "G":
            return G
        if name in ("AG", "POST"):
            return PositionSet(tuple(self.block if name == "AG" else post), True)
        raise ValueError(f"unknown position set {name!r}")

    def block_edges(self, queries: str, keys: str, first_layer: int, end_layer: int) -> EdgeBlock:
        return EdgeBlock(self.named(queries), self.named(keys), first_layer, end_layer)

    def route_cut(self, queries: str, first_layer: int, end_layer: int, keys: str = "year") -> EdgeBlock:
        """Edge block preventing `queries` (CUT_QUERIES) from attending to `keys` (`year`, `nonyear`, or `subject`)."""
        if queries not in CUT_QUERIES.get(self.form, ()):
            raise ValueError(f"route cut {queries!r} does not apply to form {self.form}")
        S, B, A, L = self.subject, self.between, self.block, (self.final,)
        no_final = tuple(i for i in A if i not in L)
        table = {"subject": (S, False), "between": (B, False), "between_and_subject": (B + S, False),
                 "after_subject": (A, True), "prompt_after_subject_but_final": (no_final, False),
                 "after_year": ((B + S + A) if self.form == "P0" else A, True),
                 "prompt_after_year_but_final": (no_final, False), "final_and_generated": (L, True)}
        key_sets = {"year": self.year, "nonyear": self.nonyear, "subject": S}
        if keys not in key_sets:
            raise ValueError(f"unknown cut keys {keys!r}")
        fixed, gen = table[queries]
        return EdgeBlock(PositionSet(tuple(sorted(set(fixed))), gen), PositionSet(tuple(key_sets[keys])), first_layer,
                         end_layer)


def locate(form: str, ids, offsets, spans: dict, body_span: tuple[int, int], special_ids,
           read_span: str = "to_prompt_end") -> PromptPositions:
    """Locate placeholder, read, block, write, between, and nonyear token spans from character offsets."""
    if form not in FORMS or len(ids) != len(offsets) or not ids:
        raise ValueError("invalid prompt")
    required = {"S"} if form == "Pn" else {"S", "Y"}
    if not required <= spans.keys() or (form == "Pn" and "Y" in spans):
        raise ValueError("missing or forbidden placeholder")
    if not 0 <= body_span[0] < body_span[1]:
        raise ValueError("invalid body span")
    tokens, straddles = {}, {}
    for name, (lo, hi) in spans.items():
        if not body_span[0] <= lo < hi <= body_span[1]:
            raise ValueError("placeholder outside body")
        hits = [i for i, (a, b) in enumerate(offsets) if b > a and b > lo and a < hi]
        if not hits:
            raise ValueError("empty placeholder span")
        tokens[name] = hits
        straddles[name] = any(offsets[i][0] < lo or offsets[i][1] > hi for i in hits)
    S, Y = tokens["S"], tokens.get("Y", [])
    if set(Y) & set(S):
        raise ValueError("year/subject token overlap")
    L = len(ids) - 1
    if form == "P0" and max(Y) >= min(S):
        raise ValueError("P0 order")
    if form == "P1" and max(S) >= min(Y):
        raise ValueError("P1 order")
    start = max(Y) + 1 if form == "P1" else max(S) + 1
    if start > L:
        raise ValueError("write span must include the final token")
    if read_span not in READ_SPANS:
        raise ValueError(f"unknown read span {read_span!r}")
    end = L if read_span == "to_prompt_end" else max(i for i, (a, b) in enumerate(offsets) if b > a and b <= body_span[1])
    if end < start:
        raise ValueError("empty read span")
    read = list(range(start, end + 1)) + ([L] if read_span == "body_plus_final" and end < L else [])
    block = read if read_span == "to_prompt_end" else list(range(start, L + 1))
    if read_span == "to_prompt_end":
        write = read
    else:
        write = list(range(min(Y), L + 1)) if form == "P1" else list(range(max(S) + 1, L + 1))
    between = list(range(max(Y) + 1, min(S))) if form == "P0" else list(range(max(S) + 1, min(Y))) if form == "P1" else []
    excluded = set(S + Y + tokens.get("Z", []) + tokens.get("R", []))

    def usable(i):
        return i not in excluded and ids[i] not in special_ids and offsets[i][1] > offsets[i][0]

    def in_body(i):
        return body_span[0] <= offsets[i][0] and offsets[i][1] <= body_span[1]

    pre = range(min(Y)) if Y else []
    nonyear = sorted((i for i in pre if usable(i) and in_body(i)), key=lambda i: -i)[:len(Y)]
    if len(nonyear) < len(Y):
        nonyear += [i for i in range(max(Y) + 1, len(ids)) if usable(i) and in_body(i)][:len(Y) - len(nonyear)]
    t = tuple
    body_start = next((i for i, (a, b) in enumerate(offsets) if b > a and a >= body_span[0]), 0)
    return PromptPositions(form, t(ids), t(S), t(Y), t(tokens.get("R", [])), t(tokens.get("Z", [])), t(read), t(block),
                           t(write), t(between), t(nonyear), read_span, straddles, body_start)


def write_aligned(a: PromptPositions, b: PromptPositions) -> bool:
    """True iff b's write span matches a's length, year offsets, and non-year token ids."""
    p, q = a.write, b.write
    ya, yb = set(a.year), set(b.year)
    return len(p) == len(q) and all((i in ya) == (j in yb) and (i in ya or a.input_ids[i] == b.input_ids[j]) for i, j in zip(p, q))


def special_token_ids(tokenizer) -> set[int]:
    """All special ids, including added chat-template tokens flagged special (which all_special_ids can miss)."""
    added = getattr(tokenizer, "added_tokens_decoder", {}) or {}
    return set(tokenizer.all_special_ids) | {i for i, t in added.items() if getattr(t, "special", False)}


def schedule_literals(row) -> dict:
    """Placeholder literals {"S", "Y", "R"} of an annual schedule row."""
    role = (row.get("role") or "").replace("-", " ")
    return {"S": row["subject_surface"], "Y": None if row["year"] is None else str(row["year"]),
            "R": role if role and row["text"].count(role) == 1 else None}


def prompt_positions(model, form: str, text: str, literals: dict, read_span: str = "to_prompt_end", *,
                     prefix: str = "", raw: bool = False) -> PromptPositions:
    """Positions of the query, with literals or query-local character spans, excluding demonstrations."""
    rendered = model.render_prompt(prefix + text, raw=raw)
    encoded = model.tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    start = rendered.find(prefix + text)
    if start < 0:
        raise ValueError("rendered chat template does not contain the question")
    start += len(prefix)
    spans = {}
    for name, literal in literals.items():
        if literal:
            if isinstance(literal, tuple):
                spans[name] = tuple(start + i for i in literal)
                continue
            if text.count(literal) != 1:
                raise ValueError(f"placeholder {name} literal {literal!r} must occur exactly once")
            lo = start + text.index(literal)
            spans[name] = (lo, lo + len(literal))
    return locate(form, list(encoded["input_ids"]), [tuple(o) for o in encoded["offset_mapping"]], spans,
                  (start, start + len(text)), special_token_ids(model.tokenizer), read_span)
