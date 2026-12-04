"""Time-related errors from the dated census answers and Layer1 tenures."""
from collections import Counter, defaultdict
from functools import cache
from math import inf
from statistics import mean

from src.data.history import memberships

BASELINES = ("uniform", "weighted_closed", "model_prior")
COLUMNS = dict(gold_stratum=str, unsupported=float, coverage=int, inventory_size=int, contemporaneous=float,
               **{f"{prefix}_{name}": float for name in BASELINES for prefix in ("chance", "excess")})


def covers(start, end, year):
    return (start is None or start <= year) and (end is None or year <= end)


def contemporaneous(spans, year):
    dated = [s for s in spans if s["start"] is not None or s["end"] is not None]
    if any(covers(s["start"], s["end"], year) for s in dated):
        return True
    return False if dated and len(dated) == len(spans) else None


def closed_length(spans, closing_year):
    intervals = [(s["start"], s["end"] if s["end"] is not None else closing_year) for s in spans]
    if not intervals or any(start is None or start > end for start, end in intervals):
        return None
    length, last = 0, -inf
    for start, end in sorted(intervals):
        length += max(0, end - max(start, last + 1) + 1)
        last = max(last, end)
    return length


def time_error_rows(answers, histories, forms):
    """Build the same-period, tenure-position, and controlled year-slope rows."""
    members = memberships(histories)
    by_model = defaultdict(list)
    for row in answers:
        if (row.get("state_kind") == "annual" and row["role"] == "native" and row["form"] in forms
                and row["time"] is not None and not row.get("excluded")):
            by_model[row["model"]].append(row)

    @cache
    def statuses(history, year):
        h = histories[history]
        return {q: contemporaneous(h.intervals.get(q, ()), year) for q in h.holders}

    @cache
    def lengths(history, closing_year):
        h = histories[history]
        return {q: closed_length(h.intervals.get(q, ()), closing_year) for q in h.holders}

    for annual in by_model.values():
        closing_year = max(r["time"] for r in annual)
        eligible = [r for r in annual if not r.get("missing") and not r.get("technical")
                    and r.get("presentation_class") != "technical"]
        priors = defaultdict(Counter)
        for r in eligible:
            h = histories[r["history"]]
            ids = r.get("endorsed") or []
            if not r.get("presentation_class"):
                raise ValueError(f"{r['unit']}: missing census presentation class")
            if r["presentation_class"] != "refusal" and len(ids) == 1 and ids[0] in h.holders:
                priors[h.history_id][ids[0]] += 1

        for r in eligible:
            history, year, cls = r["history"], r["time"], r["presentation_class"]
            h = histories[history]
            base = {k: r[k] for k in ("study", "model", "unit", "history", "subject", "time", "form", "arm", "role")}
            G, U = r.get("primary_applicable"), r.get("primary_uncertain")
            if G is None or U is None:
                app = h.applicability(year)
                G = app["applicable_ids"] if G is None else G
                U = app["uncertain_ids"] if U is None else U
            gold = "has-G" if G else "U-only" if U else "gold-null"
            outcome = dict(base, relation=cls, unsupported=float(cls == "unsupported_name"),
                           inventory_size=len(h.holders), gold_stratum=gold)
            # The year-slope control counts covering statements, including fully undated ones.
            span_count = sum(covers(s["start"], s["end"], year) for spans in h.intervals.values() for s in spans)
            yield dict(outcome, question="year_slope", coverage=span_count)
            if cls == "refusal":
                continue
            known = statuses(history, year)
            hits = sum(v is True for v in known.values())
            unknown = None in known.values()
            position = "inside" if hits else None
            if not hits and known and not unknown:
                spans = [s for q in known for s in h.intervals[q]]
                start = min(-inf if s["start"] is None else s["start"] for s in spans)
                end = max(inf if s["end"] is None else s["end"] for s in spans)
                position = "before" if year < start else "after" if year > end else "gap"
            yield dict(outcome, question="position", stratum=position, coverage=None if unknown else hits)

            if cls not in ("other_subject", "other_relation"):
                continue
            ids = r.get("endorsed") or []
            alternatives = []
            if len(ids) == 1:
                for m in members.get(ids[0], ()):
                    same_subject = m["subject_id"] == h.subject_id
                    same_relation = m["property_pid"] == h.property_pid
                    if (cls == "other_subject" and not same_subject and same_relation
                            or cls == "other_relation" and same_subject and not same_relation):
                        alternatives.append(m["history_id"])
            same_period = dict(base, question="same_period", relation=cls)
            if alternatives:
                observed = [statuses(other, year)[ids[0]] for other in alternatives]
                if None not in observed:
                    same_period["contemporaneous"] = observed_rate = mean(observed)
                    for mode in BASELINES:
                        chances = []
                        for other in alternatives:
                            status = statuses(other, year)
                            weights = (dict.fromkeys(status, 1) if mode == "uniform" else
                                       lengths(other, closing_year) if mode == "weighted_closed" else priors[other])
                            if not weights or any(w is None or status[q] is None for q, w in weights.items()):
                                break
                            chances.append(sum(w for q, w in weights.items() if status[q]) / sum(weights.values()))
                        if len(chances) == len(alternatives):
                            same_period[f"chance_{mode}"] = chance_rate = mean(chances)
                            same_period[f"excess_{mode}"] = observed_rate - chance_rate
            yield same_period
