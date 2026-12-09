"""Same-question elicitation and own-time recovery among wrong-period answers."""
from collections import defaultdict

import pandas as pd

from src.core.known import applicability, completed_answer
from src.reanalysis.answer_inputs import answer_class
from src.reanalysis.tables import analyse, config, read


def conflict_states(rows, dated_forms, native_study="answers", *, tier="primary", include_unannotated=False):
    native, recovery, witnesses, names = {}, defaultdict(list), defaultdict(set), defaultdict(set)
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
            if completed_answer(r):
                if tier == "primary" and r.get("endorsed") is not None:
                    named = set(r["endorsed"])
                if len(named) == 1:
                    holder = next(iter(named))
                    names[r["model"], r["history"], r["form"], holder].add(r["time"])
                    if answer_class(r, tier) == "correct" and holder in applicability(r, tier):
                        witnesses[r["model"], r["history"], r["form"], holder].add(r["time"])
        elif r["role"] == "treatment" and r.get("own_time") is True and r["text"] and r["missing"] != "blocked":
            recovery[state].append(r)

    def hit(r, gold):
        ids = r["identities"] or ([r["identity"]] if r["identity"] else [])
        return not r["missing"] and len(ids) == 1 and ids[0] in gold

    states = []
    for (model, history, year, form), r in native.items():
        gold = set(applicability(r, tier))
        if not completed_answer(r) or answer_class(r, tier) != "wrong_period" or (not gold and not include_unannotated):
            continue
        state = model, history, year
        elicited = any(answer_class(a, tier) == "correct" and
                       set((a.get("endorsed") if tier == "primary" else None) or a["identities"] or []) & gold
                       for other in dated_forms if other != form
                       if (a := native.get((*state, other))) and completed_answer(a))
        recovered = any(hit(a, gold) for a in recovery[state]) if recovery[state] else None
        known = any(witnesses[model, history, form, holder] - {year} for holder in gold)
        state = dict(model=model, history=history, time=year, form=form, subject=r["subject"],
                     elicited=elicited, recovered=recovered, either=elicited or bool(recovered), known=known)
        if include_unannotated:
            state.update(gold=sorted(gold), other_named=any(names[model, history, other, holder]
                         for other in dated_forms if other != form for holder in gold))
        states.append(state)
    columns = ["model", "history", "time", "form", "subject", "elicited", "recovered", "either", "known"]
    return pd.DataFrame(states, columns=columns + (["gold", "other_named"] if include_unannotated else []))


def semantic_conflicts(prompts):
    """Pool erroneous forms of the same annual state, keeping an untested recovery missing."""
    keys = ["model", "subject", "history", "time"]
    fields = {k: (k, "max") for k in ("elicited", "recovered", "either", "known")}
    if "gold" in prompts:
        fields.update(gold=("gold", "first"), other_named=("other_named", "any"))
    return prompts.groupby(keys, as_index=False).agg(**fields)


@analyse
def analyse(cfg, result):
    a, out = cfg.study, result.out
    paths = [a.inputs.rows, *a.inputs.interventions]
    answers = pd.concat([read(path) for path in paths], ignore_index=True).where(lambda r: r.notna(), None)
    prompts = conflict_states(answers, a.dated_forms, tier=a.applicability, include_unannotated=True)
    prompts.to_json(out / "prompt_states.jsonl", orient="records", lines=True)
    states = prompts[prompts.gold.map(bool)].drop(columns=["gold", "other_named"])
    pooled = states.assign(form="pooled")
    semantic = semantic_conflicts(states).assign(form="pooled")
    prompt = pd.concat([states, pooled], ignore_index=True).assign(level="prompt")
    rows = pd.concat([prompt, semantic.assign(level="semantic")], ignore_index=True)
    rows = pd.concat([rows.assign(stratum="all"),
                      rows.assign(stratum=rows.known.map({True: "known", False: "not_elicited"}))],
                     ignore_index=True)
    result.add(rows, config(a.estimands))


STAGES = {"analyse": analyse}
