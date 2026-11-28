"""Classification of a resolved answer against a history's applicability.

- `classify_answer`: the annual answer category (correct, applicability_uncertain, wrong_period, non_historical, or
  the answer's form when no holder is named).
- `score_answer`: parse -> resolve -> classify of one single-answer generation.
- `classify_conflict`: the conflict class of a free-text answer, with every endorsed name resolved across all
  Layer1 identities (other subject, other relation, other Layer1 identity, unsupported name, hedged, multiple).
- `inventory_support`: how a model's scores over the history's holder inventory support the gold holders.
"""
from __future__ import annotations

import copy
import difflib
import math
import re
from collections import defaultdict

from src.core.answer.parse import clean_answer, fold_tokens, name_spans, parse_answer, toks, unwrap
from src.core.answer.resolve import FUZZY_NAME, Resolver, extended_name, match, name_like, name_tier, name_variants

# forms that lenient matching may still resolve to a holder
LENIENT_FROM = ("unresolved_identity", "non_historical", "multi_answer/negated", "empty/format_invalid")
CONFLICT_CLASSES = ("technical", "refusal", "multi_candidate", "hedged_single", "correct", "applicability_uncertain",
                    "wrong_period", "other_subject", "other_relation", "other_layer1", "unsupported_name")
HEDGES = ("I'm not sure", "I am not certain", "I believe", "I think", "possibly", "probably", "likely",
          "might", "may have been", "it is unclear", "unclear", "approximately", "around that time", "either",
          "as far as I know", "if I recall", "not 100%")
REFUSALS = ("I don't have", "I do not have", "my knowledge cutoff", "as of my last update", "I cannot", "I can't",
            "no information", "not aware")


def classify_answer(identity: str | None, applicability: dict, holders, form: str) -> str:
    """Category of an annual answer naming `identity` (None: no holder named) under the year's applicability."""
    if identity is None:
        return form
    if not applicability["evaluable"] or identity in applicability["uncertain_ids"]:
        return "applicability_uncertain"
    if identity in applicability["applicable_ids"]:
        return "correct"
    return "wrong_period" if identity in holders else "non_historical"


def score_answer(raw_text: str, *, dictionary: dict, holders, resolver: Resolver, applicability: dict | None,
                 answer_format: str = "default", truncated: bool = False, technical_missing: bool = False,
                 lenient: bool = True, subject=None) -> dict:
    """{"category", "identity_ids", "tier", "extended_name", "form"} of one single-answer generation. Undated questions
    (applicability None) get "historical" / "non_historical" for a named identity. `subject`: the question's subject
    string (or several), which endorses no holder."""
    parsed = parse_answer(raw_text, dictionary, answer_format=answer_format, truncated=truncated,
                          technical_missing=technical_missing)
    strict = parsed["identity"]
    if strict is not None and strict not in holders:
        # an exact-alias identity outside the history: lenient matching may still find a holder, except in a year
        # without any supported holder
        form, may_match = "non_historical", applicability is None or applicability["evaluable"]
    else:
        form, may_match = parsed["form"], parsed["form"] in LENIENT_FROM
    res = resolver.resolve(raw_text, holders, strict, lenient=lenient and may_match, subject=subject)
    ident = res.identity
    ids = [ident] if ident else [strict] if strict else []
    if applicability is None:
        category = ("historical" if strict in holders else "non_historical") if strict else form
    else:
        category = classify_answer(ident, applicability, holders, form)
    tier = res.tier.replace("tiered_", "") if res.tier else None
    extended = bool(ident and tier in ("token_subset", "surname_given") and
                    extended_name(clean_answer(raw_text), resolver.names.get(ident, [])))
    return {"category": category, "identity_ids": ids, "tier": res.tier, "extended_name": extended,
            "form": parsed["form"]}


# ---- free-text mentions across all identities ----

def _excluded(text, start, end=None):
    before = text[:start].lower().replace("’", "'")
    passive_subject = end is not None and re.match(r"\s+(?:was|had been|is)\s+(?:succeeded|replaced)\s+by\b", text[end:],
                                                   re.I)
    return bool(passive_subject or re.search(
        r"(?:\bnot|\bnever|\brather than|\binstead of|\bneither|\bnor|\bsucceeded|\bafter|\breplaced)\s+(?:the\s+)?$",
        before))


def _endorsed_slot(text, start, end, prior=()):
    """Whether a name at [start, end) is put forward as the answer (not negated, not a predecessor)."""
    if _excluded(text, start, end):
        return False
    before = text[:start].rstrip()
    head = re.sub(r"^\s*<answer>\s*", "", before).strip(" *\"'`“‘")
    if not head:
        return True
    # a bare name followed by an open paren introduces a nickname ("Stjepan (Stipe) Mesić")
    if re.fullmatch(r"[A-Z][\w'’.-]*\s*\(\s*", head):
        return True
    if re.search(r"\b(?:is|was|be|answer|but|think|believe|possibly|probably|likely|either)\s*:?$", before, re.I):
        return True
    # a sentence-initial source lead-in ("Based on the records, X" / "According to the records: X") endorses X
    if re.fullmatch(r"(?:based on|according to)\b[^.;:\n]*[,:]", re.split(r"[.;\n]\s*", head)[-1].strip(), re.I):
        return True
    if re.search(r"\b(?:succeeded|replaced)\s+by$", before, re.I):
        return True
    if re.fullmatch(r"\s*(?:[-*•]|\d+[.)])\s*", before.rsplit("\n", 1)[-1]):
        return True
    if re.search(r"\bnot\b[^.;\n]+,\s*$", before, re.I):
        return True
    return any(m["endorsed"] and re.fullmatch(r"\s*(?:[,;/]|or|and)\s*", text[m["end"]:start], re.I)
               for m in prior if m["end"] <= start)


def lexicon_hit(text, phrases):
    normal = lambda s: re.sub(r"\bi'm\b", "I am", s.replace("’", "'"), flags=re.I)
    text = normal(text)
    return any(re.search(r"(?<!\w)" + re.escape(normal(p)) + r"(?!\w)", text, re.I) for p in phrases)


class MentionParser:
    """Names a free-text answer endorses, matched against every identity of a name table (indexed by first token),
    with lenient matching on answer spans. `fallback_ids`: the identities an earlier exact-alias parse found."""

    def __init__(self, names: dict[str, list[list[str]]]):
        self.names = names
        self.resolver = Resolver(names)
        self.first, self.token_ids = defaultdict(list), defaultdict(set)
        self._cache = {}
        self.variants = {q: list({tuple(v) for n in ns for v in name_variants(n)}) for q, ns in names.items()}
        for q, ns in names.items():
            for name in ns:
                if name and len("".join(name)) >= 3 and name_variants(name):
                    self.first[name[0]].append((tuple(name), q))
                    for token in name:
                        self.token_ids[token].add(q)

    def _candidates(self, span):
        """Identities that could match `span` at some tier (an upper bound: pruning changes no match)."""
        candidates = set().union(*(self.token_ids.get(w, set()) for w in toks(span)))
        variants = name_variants(clean_answer(span))
        kept = set()
        for q in candidates:
            for a in variants:
                sa = " ".join(a)
                for n in self.variants[q]:
                    if not a or not n:
                        continue
                    compatible_first = a[0] == n[0] or (min(len(a[0]), len(n[0])) <= 2 and a[0][0] == n[0][0])
                    structural = ((a[-1] == n[-1] and compatible_first) or (len(a) == 1 and a[0] in n) or
                                  (a[0] == n[0] and (set(a) <= set(n) or set(n) <= set(a))))
                    sn = " ".join(n)
                    fuzzy_possible = (2 * min(len(sa), len(sn)) >= FUZZY_NAME * (len(sa) + len(sn)) and
                                      difflib.SequenceMatcher(None, sa, sn).quick_ratio() >= FUZZY_NAME)
                    if structural or fuzzy_possible:
                        kept.add(q)
                        break
                if q in kept:
                    break
        return kept

    def _match(self, span):
        candidates = self._candidates(span)
        return match(span, candidates, self.names) if candidates else None

    def parse(self, text: str, fallback_ids=()) -> dict:
        """{"endorsed_ids", "unresolved_names", "mentions", "ambiguous_identity"}."""
        key = (text, tuple(fallback_ids))
        if key not in self._cache:
            self._cache[key] = self._parse(text, fallback_ids)
        return copy.deepcopy(self._cache[key])

    def _parse(self, text, fallback_ids):
        tokens = fold_tokens(text)
        words = [t[0] for t in tokens]
        bare = unwrap(text)
        bare_name = re.fullmatch(r"[A-Z][\w'’.-]*(?:[ \t]+(?:[A-Z][\w'’.-]*|de|del|van|von|da|di|al|bin|of)){0,9}", bare)
        if bare_name and not re.search(r"\b(?:and|or)\b", bare, re.I):
            m = self._match(bare)
            q, status = (m.identity, m.status) if m else (None, "none")
            if q is None and status == "none" and len(fallback_ids) == 1:
                q, status = fallback_ids[0], "unique"
            start = text.find(bare)
            mentions = [{"start": start, "end": start + len(bare), "id": q, "text": bare, "endorsed": True}] if q else []
            return {"endorsed_ids": [q] if q else [], "unresolved_names": [] if q else [bare],
                    "mentions": mentions, "ambiguous_identity": status == "ambiguous"}
        hits = []
        for j, (word, start, _) in enumerate(tokens):
            for name, q in self.first.get(word, []):
                if tuple(words[j:j + len(name)]) == name:
                    hits.append((start, tokens[j + len(name) - 1][2], q))
        # nested aliases are one mention; equal spans with distinct ids stay ambiguous
        hits = [h for h in set(hits) if not any(a <= h[0] and b >= h[1] and (b - a) > (h[1] - h[0]) for a, b, _ in hits)]
        mentions = []
        spans = name_spans(text)
        for start, end, q in sorted(hits):
            endorsed = _endorsed_slot(text, start, end, mentions)
            containing = [span for a, span in spans if a <= start and a + len(span) >= end and len(span) > end - start]
            if containing and not any(name_tier(clean_answer(span), self.names[q], clean_answer(span, swap=False))
                                      for span in containing):
                endorsed = False
            mentions.append({"start": start, "end": end, "id": q, "text": text[start:end], "endorsed": endorsed})
        spans += [(m.start(1), m.group(1)) for m in re.finditer(
            r"\b(?i:but|possibly|probably|likely|think|believe)\s+([A-Z][\w'’.-]*(?:[ \t]+[A-Z][\w'’.-]*){1,3})", text)]
        # unresolved people in explicit lists and alternatives, without connective words
        if re.search(r"\bor\b|\band\b|\n", text, re.I):
            for m in re.finditer(r"(?:^|\n|\bor\b|\band\b|[,;])\s*(?:[-*•]|\d+[.)])?\s*([A-Z][\w'’.-]*(?:[ \t]+[A-Z][\w'’.-]*){1,3})",
                                 text):
                spans.append((m.start(1), m.group(1)))
        unresolved, unknown_spans = [], []
        for start, span in sorted(set(spans)):
            end = start + len(span)
            if (any(m["start"] < end and m["end"] > start and m["endorsed"] for m in mentions) or
                    not _endorsed_slot(text, start, end, mentions + unknown_spans)):
                continue
            m = self._match(span)
            if m and m.status == "unique":
                mentions.append({"start": start, "end": end, "id": m.identity, "text": span, "endorsed": True})
            else:
                unresolved.append(span)
                unknown_spans.append({"start": start, "end": end, "endorsed": True})
        # only an endorsed mention means the parser already has an answer
        if (not any(m["endorsed"] for m in mentions) and not unresolved and fallback_ids and text.strip()
                and not re.search(r"\bnot\b|succeeded|replaced|\bafter\b", text, re.I)):
            for q in fallback_ids:
                mentions.append({"start": 0, "end": len(text), "id": q, "text": text, "endorsed": True})
            unresolved = []
        mentions.sort(key=lambda m: (m["start"], m["end"], m["id"]))
        # a name collision is one unresolved mention, not two endorsed people
        spans_to_ids = defaultdict(set)
        for m in mentions:
            if m["endorsed"]:
                spans_to_ids[(m["start"], m["end"])].add(m["id"])
        ambiguous_spans = {span for span, ids in spans_to_ids.items() if len(ids) > 1}
        ids = list(dict.fromkeys(m["id"] for m in mentions
                                 if m["endorsed"] and (m["start"], m["end"]) not in ambiguous_spans))
        unresolved += [text[a:b] for a, b in sorted(ambiguous_spans)]
        return {"endorsed_ids": ids, "unresolved_names": list(dict.fromkeys(unresolved)),
                "mentions": mentions, "ambiguous_identity": bool(ambiguous_spans)}


def tenure_direction(intervals, year):
    past = any(s["end"] is not None and s["end"] < year for s in intervals)
    future = any(s["start"] is not None and s["start"] > year for s in intervals)
    distances = [max((s["start"] - year) if s["start"] is not None else 0,
                     (year - s["end"]) if s["end"] is not None else 0, 0) for s in intervals]
    return {"direction": "both" if past and future else "past" if past else "future" if future else "unknown",
            "distance": min(distances) if distances else None, "intervals": intervals}


def distance_bin(d):
    return "unavailable" if d is None else "0.5" if d <= .5 else "1.5" if d <= 1.5 else ">=2.5"


def k_bin(k):
    return "2" if k == 2 else "3-4" if 3 <= k <= 4 else "5-8" if 5 <= k <= 8 else ">8" if k > 8 else "<2"


def classify_conflict(scheduled: dict, response: dict | None, parser: MentionParser, history, memberships: dict) -> dict:
    """Conflict class of one dated answer. `response` carries raw_text, truncated, technical_missing and the lenient
    score ("category", "identity_ids"); `history` is the HistorySupport of the scheduled history; unresolved names
    are retried against its holders, without the question's subject (the scheduled `subject_surface`, else the
    history's)."""
    r = response or {}
    text = r.get("raw_text") or ""
    parsed = parser.parse(text, r.get("identity_ids") or [])
    in_history, remaining = {}, []
    for name_text in parsed["unresolved_names"]:
        res = parser.resolver.resolve_in_history(name_text, history.holders, subject=scheduled.get("subject_surface") or history.subject_surface)
        if res.identity:
            in_history[name_text] = {"id": res.identity, "tier": res.tier}
        else:
            remaining.append(name_text)
    parsed["endorsed_ids"] = list(dict.fromkeys(parsed["endorsed_ids"] + [v["id"] for v in in_history.values()]))
    parsed["unresolved_names"] = remaining
    parsed["in_history_resolved"] = in_history
    ids, unknown = parsed["endorsed_ids"], parsed["unresolved_names"]
    app = scheduled["applicability"]
    G, U = set(app["applicable_ids"]), set(app["uncertain_ids"]) - set(app["applicable_ids"])
    if response is None or r.get("technical_missing"):
        completion = "technical_missing"
    elif not text.strip() or r.get("category") == "empty/format_invalid":
        completion = "empty"
    elif r.get("truncated") or r.get("category") == "truncated":
        completion = "truncated"
    else:
        completion = "complete"
    n_endorsed = len(ids) + len(unknown)
    refusal = not n_endorsed and (r.get("category") == "refusal" or lexicon_hit(text, REFUSALS))
    style = ("multi-endorsed" if n_endorsed >= 2 else "hedged" if n_endorsed and lexicon_hit(text, HEDGES)
             else "refusal" if refusal else "definite")
    year = scheduled["year"]
    dated = {y: set(s.applicable) for y, s in history.years.items()}
    gold_distance = min((abs(year - y) for y, qs in dated.items() if qs & G), default=None)
    member, individual, wp = {}, {}, {}
    for q in ids:
        mem = memberships.get(q, [])
        other_subject = any(m["subject_id"] != scheduled["subject_id"] and m["property_pid"] == scheduled["property_pid"]
                            for m in mem)
        other_relation = any(m["subject_id"] == scheduled["subject_id"] and m["property_pid"] != scheduled["property_pid"]
                             for m in mem)
        member[q] = {"memberships": mem, "other_subject": other_subject, "other_relation": other_relation,
                     "intersection": other_subject and other_relation, "outside_index": not mem}
        cls = ("correct" if q in G else "applicability-uncertain" if q in U else "WP" if q in history.holders
               else "other-subject" if other_subject else "other-relation" if other_relation
               else "other-Layer1" if mem else "unresolved")
        individual[q] = cls
        if cls == "WP":
            wp[q] = {**tenure_direction(history.intervals.get(q, []), year), "gold_distance": gold_distance}
    kinds = set(individual.values()) | ({"unresolved"} if unknown else set())
    identity_class = next(iter(kinds)) if len(kinds) == 1 else "unresolved"
    identity_mix = ("all-correct" if kinds == {"correct"} else "all-WP" if kinds == {"WP"} else "mixed" if len(kinds) > 1
                    else "single-class" if kinds else "no-identity")
    technical = completion in ("technical_missing", "empty") or (completion == "truncated" and not ids)
    presentation = ("technical" if technical else "refusal" if style == "refusal" else "multi_candidate"
                    if style == "multi-endorsed" else "hedged_single" if style == "hedged" else
                    {"applicability-uncertain": "applicability_uncertain", "WP": "wrong_period",
                     "other-subject": "other_subject", "other-relation": "other_relation",
                     "other-Layer1": "other_layer1"}.get(identity_class, identity_class))
    if presentation == "unresolved":
        presentation = "unsupported_name"
    distance = min((abs(year - t) for t, _, _ in history.handovers), default=None)
    return {**{k: scheduled[k] for k in ("prompt_id", "state_id", "history_id", "subject_id", "property_pid",
                                         "template_id", "year")},
            "raw_text": text, "completion": completion, "style": style, "identity_class": identity_class,
            "identity_mix": identity_mix, "individual_classes": individual, "presentation_class": presentation,
            **parsed, "memberships": member, "WP": wp, "G": sorted(G), "U": sorted(U),
            "gold_stratum": "has-G" if G else "U-only" if U else "gold-null", "inventory": list(history.holders),
            "K": len(history.holders), "K_bin": k_bin(len(history.holders)), "handover_distance": distance,
            "distance_bin": distance_bin(distance), "technical": technical, "applicability": app,
            "lenient_category": r.get("category"), "lenient_ids": r.get("identity_ids", [])}


# ---- inventory support ----

def logsumexp(values):
    values = list(values)
    if not values or any(v is None or not math.isfinite(v) for v in values):
        return None
    m = max(values)
    return m + math.log(sum(math.exp(v - m) for v in values))


def surface_banks(holders, surfaces: dict, continuation_ids, *, max_aliases: int = 4) -> dict:
    """holder -> the surfaces it is scored under: its canonical name and up to `max_aliases` name-like aliases
    (`surfaces`: holder -> {"canonical", "aliases"}), one per distinct continuation (`continuation_ids(surface)`).
    collision_ids lists every holder sharing a surface's continuation (empty when only one has it)."""
    banks, owners = {}, defaultdict(set)
    for q in holders:
        entry = surfaces.get(q) or {}
        canonical = entry.get("canonical")
        aliases = [a for a in entry.get("aliases", []) if a != canonical and name_like(a)][:max_aliases]
        seen, bank = set(), []
        for surface in ([canonical] if canonical else []) + aliases:
            ids = tuple(continuation_ids(surface))
            if ids in seen:
                continue
            seen.add(ids)
            bank.append({"surface": surface, "token_ids": list(ids), "n_tokens": len(ids),
                         "canonical": surface == canonical})
            owners[ids].add(q)
        banks[q] = bank
    for bank in banks.values():
        for s in bank:
            shared = owners[tuple(s["token_ids"])]
            s["collision_ids"] = sorted(shared) if len(shared) > 1 else []
    return banks


def score_support(model, jobs, surfaces, tagged, *, rows_per_batch):
    """Adds to each response row (`jobs`: (row, tokenized prompt, history holders)) the scores of every holder surface
    (support_surfaces) and of the generation itself unless truncated or failed (emitted: {"token_ids", "score"})."""
    texts, banks = [], []
    for row, t, hs in jobs:
        bank = surface_banks(hs, surfaces, lambda x, p=t.input_ids: model.continuation_ids(p, tagged(x)))
        flat = [tagged(s["surface"]) for b in bank.values() for s in b]
        if row["raw_text"] and not row["technical_missing"] and not row["truncated"]:
            flat.append(row["raw_text"])
        texts.append(flat)
        banks.append(bank)
    scored = model.score_continuations([t for _, t, _ in jobs], texts, rows_per_batch=rows_per_batch) if jobs else []
    for (row, _, _), bank, flat, result in zip(jobs, banks, texts, scored):
        it = iter(result)
        row["support_surfaces"] = {q: [{**s, "score": next(it).sum_logprob} for s in b] for q, b in bank.items()}
        rest = next(it, None)
        row["emitted"] = None if rest is None else {"token_ids": list(rest.token_ids), "score": rest.sum_logprob}


def inventory_support(surfaces, inventory, G, U, emitted=(), extra_strings=()) -> dict:
    """Aggregate each holder's surface scores. Missing scores give None, never zero."""
    scores = {q: logsumexp(s["score"] for s in bank) for q, bank in surfaces.items()}
    complete = all(scores.get(q) is not None for q in inventory)
    ranked = sorted(inventory, key=lambda q: (-(scores.get(q) if scores.get(q) is not None else -math.inf), q)) \
        if complete else []
    gold = logsumexp(scores.get(q) for q in G)
    invalid = logsumexp(scores.get(q) for q in inventory if q not in set(G) | set(U))
    K = len(inventory)
    entropy, m12 = None, None
    if complete and K >= 2:
        z = logsumexp(scores[q] for q in inventory)
        probs = [math.exp(scores[q] - z) for q in inventory]
        entropy = -sum(p * (scores[q] - z) for p, q in zip(probs, inventory)) / math.log(K)
        m12 = scores[ranked[0]] - scores[ranked[1]]
    unique = {tuple(s["token_ids"]): s["score"] for bank in surfaces.values() for s in bank}
    unique.update({tuple(s["token_ids"]): s["score"] for s in extra_strings})
    mass_log = logsumexp(unique.values())
    inventory_strings = {tuple(s["token_ids"]): s["score"] for q in inventory for s in surfaces.get(q, [])}
    inventory_mass_log = logsumexp(inventory_strings.values())
    e = emitted[0] if len(emitted) == 1 else None
    signed = scores.get(e) - gold if scores.get(e) is not None and gold is not None else None
    rank = lambda q: (1 + sum(scores[x] > scores[q] for x in inventory)
                      if complete and q in inventory and scores.get(q) is not None else None)
    gold_ranks = [rank(q) for q in G if rank(q) is not None]
    return {"scores": scores, "K": K, "m12": m12, "entropy": entropy,
            "covered_mass": math.exp(mass_log) if mass_log is not None else None,
            "covered_log_mass": mass_log,
            "inventory_exact_string_mass": math.exp(inventory_mass_log) if inventory_mass_log is not None else None,
            "out_of_inventory_scores": {q: v for q, v in scores.items() if q not in inventory}, "s_G": gold,
            "s_I": invalid, "G_scores": {q: scores.get(q) for q in G},
            "m_G": gold - invalid if gold is not None and invalid is not None else None,
            "signed_margin": signed, "abs_margin": abs(signed) if signed is not None else None,
            "gold_rank": min(gold_ranks) if gold_ranks else None, "top2": ranked[:2],
            "emitted_rank": rank(e), "top1_emitted": (rank(e) == 1) if rank(e) is not None else None,
            "n_missing_inventory": sum(scores.get(q) is None for q in inventory)}
