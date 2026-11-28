"""Question-level inputs shared by the reanalyses of the T1 and T2 runs."""
from collections import defaultdict

from src.core.known import saved_answer
from src.core.table import score_bank
from src.reanalysis.tables import read
from src.reanalysis.value_support import StatePredictors, SupportFit


def labeled_applicable(row):
    """Applicability from native labels, including older rows with only a gold label."""
    labels = row["labels"] or {}
    return labels.get("applicable", row.get("applicable") or ([labels["gold"]] if labels.get("gold") else []))


class AnswerInputs:
    def __init__(self, rows_path, scores_path):
        rows, scores = read(rows_path), read(scores_path, "scores")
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
                       if r.get("state_kind") == "annual" and r["role"] == "native" and not r.get("excluded")]
        scores = scores.dropna(subset=["value"])
        self.full = score_bank(scores, "full")
        self.holder = score_bank(scores, "holder")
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
            # An explicit empty primary set stays empty, and endorsement is a presentation judgment.
            if r.get("primary_applicable") == []:
                label["G"] = []
            self.states[(*key, year)] = dict(G=label["G"], U=label["U"], cls=r.get("presentation_class"),
                                               endorsed=r.get("endorsed") or [], hd=r.get("handover_distance"))
            for holder in label["G"]:
                self.periods[m, h][holder].add(year)

    def predictors(self, model, *, far, window):
        states = {}
        for (m, h, f), rows in self.dated.items():
            if m != model:
                continue
            eligible = {y: dict(self.states[m, h, f, y], scores=self.holder[r["row"]])
                        for y, r in rows.items() if not r["missing"] and not r.get("technical") and r["row"] in self.holder}
            if eligible:
                states[h, f] = eligible
        valid = {h: periods for (m, h), periods in self.periods.items() if m == model}
        subject = {h: self.subject[model, h] for h, _ in states}
        return StatePredictors(SupportFit(states, valid, subject), far=far, window=window) if states else None
