"""Question-level inputs shared by the reanalyses of the answers and context runs."""
from collections import defaultdict

from src.core.known import LEGACY_CATEGORIES, completed_answer, saved_answer
from src.core.table import score_bank
from src.reanalysis.tables import read
from src.reanalysis.value_support import StatePredictors, SupportFit


def answer_class(row, tier):
    """Use the presentation judgment for primary applicability when available."""
    rel = row.get("relation")
    return ((row.get("presentation_class") if tier == "primary" else None)
            or row.get("category") or LEGACY_CATEGORIES.get(rel, rel))


def dated_key(row):
    return tuple(row[k] for k in ("model", "history", "time", "form"))


def resolved_answers(rows, outcomes):
    """Attach completion and primary labels to saved score rows without changing score IDs."""
    labels = {}
    models = rows.model.unique()
    for r in outcomes.to_dict("records"):
        if r.get("history_id") is not None and r.get("template_id") in ("P0", "P1"):
            if len(models) != 1:
                raise ValueError("use one model's score table with its census taxonomy")
            r = dict(r, model=models[0], history=r["history_id"], time=r["year"], role="native",
                     form="year_first" if r["template_id"] == "P0" else "year_last",
                     primary_applicable=r["G"], primary_uncertain=r["U"], endorsed=r["endorsed_ids"])
        if (r["role"] == "native" and r["time"] is not None
                and r.get("state_kind") in (None, "annual")):
            key = dated_key(r)
            if key in labels:
                raise ValueError(f"duplicate resolved answer: {key}")
            labels[key] = r
    fields = ("done", "answer_form", "completion", "technical", "presentation_class", "endorsed",
              "primary_applicable", "primary_uncertain", "handover_distance", "excluded")
    recs = rows.to_dict("records")
    for r in recs:
        if r["role"] != "native" or r["time"] is None or r.get("state_kind") not in (None, "annual"):
            continue
        ref = labels[dated_key(r)]
        r.update({k: ref[k] for k in fields if ref.get(k) is not None})
        if ref["missing"]:
            r["missing"] = ref["missing"]
    return type(rows)(recs, dtype=object).where(lambda frame: frame.notna(), None)


def answer_score_bank(rows, scores):
    """Candidate banks for completed answers. New surface scores require an emitted score."""
    eligible = {r["row"] for r in rows.to_dict("records") if completed_answer(r) and not r.get("excluded")}
    if scores.kind.eq("surface").any() or scores.kind.eq("emitted").any():
        emitted = set(scores.loc[scores.kind.eq("emitted") & scores.value.notna(), "row"])
        dated = set(rows.loc[rows.role.eq("native") & rows.time.notna(), "row"])
        eligible -= dated - emitted
    scores = scores[scores.row.isin(eligible)]
    return score_bank(scores) | score_bank(scores, "holder")


class AnswerInputs:
    def __init__(self, rows_path, scores_path, *, outcomes=None, undated=None):
        rows, scores = read(rows_path), read(scores_path, "scores")
        if outcomes:
            rows = resolved_answers(rows, read(outcomes))
        records = rows.to_dict("records")
        verifies = {(r["model"], r["unit"]): r for r in records if r.get("state_kind") == "verify"}
        self.recognition = defaultdict(lambda: (set(), set()))
        for (m, _), r in verifies.items():
            foil = verifies.get((m, r.get("matched_prompt")), {})
            yes, no = r.get("p_yes"), foil.get("p_yes")
            if r.get("assertion_true") and yes is not None and no is not None:
                recognised, scored = self.recognition[m, r["history"]]
                scored.add(r["asserted"])
                if yes >= .8 and no <= .2:
                    recognised.add(r["asserted"])
        self.annual = [r for r in records
                       if r.get("state_kind") in (None, "annual") and r["role"] == "native" and not r.get("excluded")]
        scores = scores.dropna(subset=["value"])
        self.full = score_bank(scores, "full")
        self.holder = answer_score_bank(rows, scores)
        self.periods = defaultdict(lambda: defaultdict(set))
        self.dated = defaultdict(dict)
        self.undated = {}
        self.subject = {}
        self.states = {}
        for r in self.annual:
            m, h, f, year = r["model"], r["history"], r["form"], r["time"]
            self.subject[m, h] = r["subject"]
            if year is None:
                if f == "undated":
                    self.undated[m, h] = r
                continue
            key = m, h, f
            if year in self.dated[key]:
                raise ValueError(f"duplicate dated answer: {key}, {year}")
            self.dated[key][year] = r
            label = saved_answer(r)
            endorsed = r.get("endorsed")
            uncertain = r.get("primary_uncertain")
            self.states[(*key, year)] = dict(G=label["G"], U=label["U"] if uncertain is None else uncertain,
                                             cls=answer_class(r, "primary"),
                                             endorsed=(r["identities"] or []) if endorsed is None else endorsed,
                                             hd=r.get("handover_distance"))
            for holder in label["G"]:
                self.periods[m, h][holder].add(year)
        if undated:
            for r in read(undated).to_dict("records"):
                if r["form"] == "undated" and r["role"] == "native":
                    self.undated[r["model"], r["history"]] = r

    def predictors(self, model, *, far, window):
        states = {}
        for (m, h, f), rows in self.dated.items():
            if m != model:
                continue
            eligible = {y: dict(self.states[m, h, f, y], scores=self.holder[r["row"]])
                        for y, r in rows.items() if r["row"] in self.holder}
            if eligible:
                states[h, f] = eligible
        valid = {h: periods for (m, h), periods in self.periods.items() if m == model}
        subject = {h: self.subject[model, h] for h, _ in states}
        return StatePredictors(SupportFit(states, valid, subject), far=far, window=window) if states else None
