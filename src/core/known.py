"""Native answer states and witness flags by model, history, time and form."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import pandas as pd

from src.core.answer import relation

STATE_COLUMNS = ("id", "subject", "model", "history", "time", "form", "holder", "answer", "relation", "answered_time",
                 "known_any_time", "known_other_time", "elicited_same_time", "recalled", "recalled_count", "recognised",
                 "fold", "split", "handover_distance")


@dataclass
class Known:
    table: pd.DataFrame

    def __post_init__(self):
        for c in STATE_COLUMNS:
            if c not in self.table.columns:
                self.table[c] = None

    def states(self, *, form: str | None = None, where=()) -> pd.DataFrame:
        s = self.table if form is None else self.table[self.table["form"] == form]
        for p in where:
            s = s[p(s)]
        return s

    def at(self, history: str, time: int, form: str | None = None) -> pd.Series | None:
        s = self.table[(self.table["history"] == history) & (self.table["time"] == time)]
        s = s if form is None else s[s["form"] == form]
        return None if s.empty else s.iloc[0]

    @classmethod
    def from_rows(cls, native: pd.DataFrame, **extra) -> "Known":
        """Build dated native states, preferring planning labels where present."""
        n = native[native["arm"] == "native"]
        if "state_kind" in n:
            n = n[n["state_kind"].isin(("annual", "planning", "cue")) & n["time"].notna()]
        if "planning_category" in n and (p := n["planning_category"].notna()).any():
            n = n.copy()
            labels = pd.DataFrame([saved_answer(r, planning=True) for r in n.loc[p].to_dict("records")],
                                  index=n.index[p], dtype=object)
            n.loc[p, "identity"] = labels["identity"]
            n.loc[p, "relation"] = labels["relation"]
            n.loc[p, "applicable"] = labels["G"]
            n.loc[p, "labels"] = labels["holder"].map(lambda q: {"gold": q} if q else {})
            n.loc[p, "landing_time"] = labels["landing_time"]
        t = pd.DataFrame({"id": n["unit"], "subject": n["subject"], "history": n["history"], "time": n["time"],
                          "form": n["form"], "holder": n["labels"].map(lambda d: (d or {}).get("gold")),
                          "answer": n["identity"], "relation": n["relation"].replace(PLANNING_RELATIONS),
                          "fold": n["fold"], "split": n["split"]})
        for column in ("model", "handover_distance", "recalled_count"):
            if column in n:
                t[column] = n[column]
        return cls(t.assign(**(_witnesses(n, t) | extra)).reset_index(drop=True))


WITNESS_COLUMNS = ("answered_time", "known_any_time", "known_other_time", "elicited_same_time", "recalled", "recognised")

PLANNING_RELATIONS = {c: relation(c) for c in ("correct", "wrong_period")}
LEGACY_CATEGORIES = {v: k for k, v in PLANNING_RELATIONS.items()}


def completed_answer(row):
    """Whether an observed generation can supply answer-dependent scores or labels."""
    return (not row.get("missing") and not row.get("technical")
            and row.get("done") is not False
            and "truncated" not in (row.get("completion"), row.get("answer_form"), row.get("category")))


def applicability(row, tier="primary"):
    """Read the selected applicability set; an explicit empty list stays empty."""
    if tier == "primary":
        primary = row.get("primary_applicable")
        if primary is not None:
            return primary
    elif tier != "labeled":
        raise ValueError(f"unknown applicability tier {tier!r}")
    return labeled_applicable(row)


def labeled_applicable(row):
    labels = row.get("labels") or {}
    for value in (labels.get("applicable"), row.get("applicable")):
        if value is not None:
            return value
    return [labels["gold"]] if labels.get("gold") else []


def saved_answer(row, *, planning=False) -> dict:
    """Read the labeled answer and applicability from a saved native row."""
    category, rel = row.get("category"), row.get("relation")
    if category is None:
        category = LEGACY_CATEGORIES.get(rel, rel)
    identity = row.get("identity")
    ids = list(row.get("identity_ids") or row.get("identities") or ([identity] if identity else []))
    if identity is None and len(ids) == 1:
        identity = ids[0]
    G = list(applicability(row))
    holder = (row.get("labels") or {}).get("gold")
    landing = row.get("landing_time")
    if planning and row.get("planning_category") is not None:
        category, identity = row["planning_category"], row.get("planning_identity")
        ids = [identity] if identity else []
        G, holder, landing = list(row.get("planning_applicable") or []), row.get("planning_gold"), None
        rel = relation(category)
    return {"category": category, "relation": PLANNING_RELATIONS.get(category, rel or category),
            "identity": identity, "identity_ids": ids, "holder": holder, "G": G,
            "U": list(row.get("uncertain") or []), "endorsed_ids": list(row.get("endorsed") or ids),
            "presentation_class": row.get("presentation_class") or category, "landing_time": landing}


def _witnesses(n, states):
    correct, at_time, valid = defaultdict(set), defaultdict(set), defaultdict(set)
    items = n.to_dict("records")
    for r, s in zip(items, states.to_dict("records")):
        model = r.get("model")
        history, year, form = s["history"], s["time"], s["form"]
        if history is None or pd.isna(year):
            continue
        ids = r["applicable"] if r.get("planning_category") is not None else applicability(r)
        for q in ids:
            valid[model, history, form, q].add(year)
        named = r.get("identity")
        eligible = named == s["holder"] if r.get("planning_category") else named in ids
        if eligible and named and s["relation"] == "asked" and not r.get("missing"):
            correct[model, history, form, named].add(year)
            at_time[model, history, year, named].add(form)

    out = {key: [] for key in WITNESS_COLUMNS}
    for r, s in zip(items, states.to_dict("records")):
        model = r.get("model")
        h, y, f, q = (s[k] for k in ("history", "time", "form", "holder"))
        years = correct.get((model, h, f, q), set())
        landing = valid.get((model, h, f, s["answer"]), set()) if s["relation"] == "other_holder" and not pd.isna(y) else set()
        nearest = min(landing, key=lambda t: (abs(t - y), t), default=None)
        out["answered_time"].append(r.get("landing_time") if r.get("landing_time") is not None else nearest)
        out["known_any_time"].append(bool(years))
        out["known_other_time"].append(bool(years - {y}) if not pd.isna(y) else False)
        out["elicited_same_time"].append(bool(at_time.get((model, h, y, q), set()) - {f}))
        out["recalled"].append(None if r.get("recalled_ids") is None else bool(r["recalled_ids"]))
        out["recognised"].append(bool(r.get("recognised_ids")))
    return out
