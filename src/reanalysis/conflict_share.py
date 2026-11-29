"""Same-question elicitation and own-time recovery among wrong-period answers."""
from collections import defaultdict

import pandas as pd

from src.core.known import applicability
from src.core.stats import estimate
from src.reanalysis.answer_inputs import answer_class
from src.reanalysis.tables import config, read, write


def conflict_states(rows, dated_forms, native_study="answers", *, tier="primary"):
    native, recovery, witnesses = {}, defaultdict(list), defaultdict(set)
    for r in rows.to_dict("records"):
        state = r["model"], r["history"], r["time"]
        question = (*state, r["form"])
        named = set(r["identities"] or [])
        if r["role"] == "native" and (r["study"] != native_study or r.get("state_kind") == "planning"
                                      or r.get("excluded") is True):
            continue
        if r["role"] == "native" and r["form"] in dated_forms and r["time"] is not None:
            if question in native:
                raise ValueError(f"duplicate native question: {question}")
            native[question] = r
            if answer_class(r, tier) == "correct" and not r["missing"]:
                if tier == "primary" and r.get("endorsed") is not None:
                    named = set(r["endorsed"])
                for holder in named.intersection(applicability(r, tier)):
                    witnesses[r["model"], r["history"], r["form"], holder].add(r["time"])
        elif r["role"] == "treatment" and r.get("own_time") is True and r["text"] and r["missing"] != "blocked":
            recovery[state].append(r)

    def hit(r, gold):
        ids = r["identities"] or ([r["identity"]] if r["identity"] else [])
        return not r["missing"] and len(ids) == 1 and ids[0] in gold

    states = []
    for (model, history, year, form), r in native.items():
        gold = set(applicability(r, tier))
        if r["missing"] or answer_class(r, tier) != "wrong_period" or not gold:
            continue
        state = model, history, year
        elicited = any(answer_class(a, tier) == "correct" and
                       set((a.get("endorsed") if tier == "primary" else None) or a["identities"] or []) & gold
                       for other in dated_forms if other != form
                       if (a := native.get((*state, other))) and not a["missing"])
        recovered = any(hit(a, gold) for a in recovery[state]) if recovery[state] else None
        known = any(witnesses[model, history, form, holder] - {year} for holder in gold)
        states.append(dict(model=model, history=history, time=year, form=form, subject=r["subject"],
                           elicited=elicited, recovered=recovered, either=elicited or bool(recovered), known=known))
    return pd.DataFrame(states, columns=["model", "history", "time", "form", "subject",
                                         "elicited", "recovered", "either", "known"])


def analyse(cfg, out):
    a = cfg.study
    paths = [a.inputs.rows, *a.inputs.interventions]
    states = conflict_states(pd.concat([read(path) for path in paths], ignore_index=True), a.dated_forms,
                             tier=a.applicability)
    pooled = states.assign(form="pooled")
    keys = ["model", "form", "history", "time", "subject"]
    semantic = pooled.groupby(keys, as_index=False)[["elicited", "recovered", "either", "known"]].max()
    prompt = pd.concat([states, pooled], ignore_index=True).assign(level="prompt")
    rows = pd.concat([prompt, semantic.assign(level="semantic")], ignore_index=True)
    rows = pd.concat([rows.assign(stratum="all"),
                      rows.assign(stratum=rows.known.map({True: "known", False: "not_elicited"}))],
                     ignore_index=True)
    estimates, units = estimate(rows, None, config(a.estimands), B=a.B, seed=a.seed)
    write(out, estimates, units=units)


STAGES = {"analyse": analyse}
