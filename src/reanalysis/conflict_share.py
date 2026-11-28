"""Same-question elicitation and own-time recovery among wrong-period answers."""
import random
from collections import defaultdict

import numpy as np
import pandas as pd

from src.reanalysis.answer_inputs import labeled_applicable
from src.reanalysis.models import percentile_interval
from src.reanalysis.tables import cells, estimate, read, write


def conflict_states(rows, dated_forms, cue_forms, duplicate_cue, native_study="answers"):
    native, cues, recovery, witnesses = {}, defaultdict(list), defaultdict(list), defaultdict(set)
    for r in rows.to_dict("records"):
        state = r["model"], r["history"], r["time"]
        question = (*state, r["form"])
        named = set(r["identities"] or [])
        if r["role"] == "native" and r["study"] != native_study:   # an intervention study's own native rows
            continue
        if r["role"] == "native" and r["form"] in dated_forms and r["time"] is not None:
            if r.get("state_kind") == "planning" and question in native:
                continue
            if question in native:
                raise ValueError(f"duplicate native question: {question}")
            native[question] = r
            if r["relation"] == "asked" and not r["missing"]:
                for holder in named.intersection(labeled_applicable(r)):
                    witnesses[r["model"], r["history"], r["form"], holder].add(r["time"])
        elif not r["missing"] and r["role"] == "native" and r["form"] in cue_forms:
            cues[state].append(r)
        elif r["role"] == "treatment" and r.get("own_time") is True and r["text"] and r["missing"] != "blocked":
            recovery[state].append(r)

    def hit(r, gold):
        ids = r["identities"] or ([r["identity"]] if r["identity"] else [])
        return not r["missing"] and len(ids) == 1 and ids[0] in gold

    states = []
    for (model, history, year, form), r in native.items():
        gold = set(labeled_applicable(r))
        if r["missing"] or r["relation"] != "other_holder" or not gold:
            continue
        state = model, history, year
        alternate = any(a["relation"] == "asked" and set(a["identities"] or []) & gold
                        for other in dated_forms if other != form
                        if (a := native.get((*state, other))) and not a["missing"])
        elicited = alternate or any(hit(a, gold) for a in cues[state] if duplicate_cue.get(form) != a["form"])
        recovered = any(hit(a, gold) for a in recovery[state]) if recovery[state] else None
        known = any(witnesses[model, history, form, holder] - {year} for holder in gold)
        states.append(dict(model=model, history=history, time=year, form=form, subject=r["subject"],
                           elicited=elicited, recovered=recovered, either=elicited or bool(recovered), known=known))
    return pd.DataFrame(states, columns=["model", "history", "time", "form", "subject",
                                         "elicited", "recovered", "either", "known"])


def analyse(cfg, out):
    a = cfg.study
    states = conflict_states(pd.concat([read(path) for path in a.inputs.rows], ignore_index=True),
                             a.dated_forms, a.cue_forms, a.duplicate_cue)
    pooled = states.assign(form="pooled")
    semantic = pooled.groupby(["model", "form", "history", "time", "subject"], sort=False, as_index=False).agg({"elicited": "max", "recovered": "max", "either": "max", "known": "max"})
    results, units = [], []
    for level, rows in (("prompt", states), ("prompt", pooled), ("semantic", semantic)):
        for cell, group in cells(rows):
            for stratum, selected in (("all", group), ("known", group[group.known]),
                                      ("not_elicited", group[~group.known])):
                by = {**cell, "level": level, "stratum": stratum}
                for name in a.estimands:
                    counts = selected.groupby("subject")[name].agg(["sum", "count"])
                    counts = counts[counts["count"] > 0]
                    if counts.empty:
                        continue
                    num, den = counts["sum"].to_numpy(int), counts["count"].to_numpy(int)
                    n = len(counts)
                    rng = random.Random(a.seed)   # Preserve the saved interval at the configured draw count.
                    picks = np.array([rng.choices(range(n), k=n) for _ in range(a.B)])
                    draws = num[picks].sum(axis=1) / den[picks].sum(axis=1)
                    results.append(estimate(name, by, "ratio", num.sum() / den.sum(), percentile_interval(draws), n_units=n,
                                            n_rows=int(den.sum()), B=a.B, seed=a.seed, unit="subject"))
                    units.extend(dict(estimand=name, by=by, unit=u, num=int(x), den=int(d))
                                 for u, x, d in zip(counts.index, num, den))
    write(out, results, units=units)


STAGES = {"analyse": analyse}
