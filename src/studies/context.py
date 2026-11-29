"""Holder choices after reference notes or fictional records are placed in context."""
from collections import defaultdict
from functools import partial
from itertools import product

import pandas as pd

from src.core import table
from src.core.answer.contexts import choice_of, classify_note
from src.core.answer.parse import toks
from src.core.answer.resolve import display_names, load_names
from src.core.outcomes import hit, margin
from src.data.excluded_subjects import EXCLUDED_SUBJECTS
from src.data.materials import load_materials
from src.data.prompts import AnswerFormat, load_templates, relation_text
from src.scenarios.two_records import panel_prompts
from src.studies.leader_answers import run_leader
from src.study.runner import run_info
from src.study.text import TextJob, run_text, write_estimates
from src.utils.hashing import seeded_key

EXTRA = {"classification": str, "recalled": bool, "recognised": bool, "condition": str, "dated_role": str,
         "order": str, "copies": int, "swap": int, "mismatch": int, "selected_period": int, "pattern": str,
         "pool": str, "decade": int}
RELATION = {"A": "asked", "w": "other_holder", "other_wrong_period": "other_holder", "z": "other_subject",
            "uncertain": "unsupported", "unresolved": "unsupported", "non_historical": "other_identity"}
FORM = {"multi": "several", "missing": None, "truncated": "truncated", "refusal": "refusal", "empty": "empty"}


def _qkey(q):
    return int(q[1:]) if q[1:].isdigit() else 10 ** 12


def note_states(rows, foils, names, *, cap, keys) -> list[dict]:
    """Select supported year-first states with a year-last counterpart, an earlier holder and a same-role foil.
    Use hash order for foil selection and the per-history cap."""
    annual = [r for r in rows if r.get("state_kind") == "annual" and r["time"] is not None and not r["excluded"]]
    later = {r["state"] for r in annual if r["form"] == "year_last"}
    first = sorted((r for r in annual if r["form"] == "year_first"), key=lambda r: r["state"])
    timeline = defaultdict(dict)
    for r in first:
        timeline[r["history"]][int(r["time"])] = r
    chosen = defaultdict(list)
    for r in first:
        h, year, A, U = r["history"], int(r["time"]), set(r["applicable"]), set(r["uncertain"])
        supported = sorted({q for q in (r["recalled_ids"] or []) + r["recognised_ids"] if q in names}, key=_qkey)
        earlier = next(((y, q) for y in sorted(timeline[h], reverse=True) if y < year
                        for q in sorted((q for q in timeline[h][y]["applicable"] if q not in A | U
                                         and q not in timeline[h][y]["uncertain"] and q in names), key=_qkey)), None)
        z = sorted((q for q in foils.get(h, []) if q not in {*r["inventory"], *A, *U} and q in names),
                   key=lambda q: seeded_key(keys.foil, h, q))
        if not (r["evaluable"] and A and supported and earlier and z and r["state"] in later):
            continue
        (tw, w), a = earlier, supported[0]
        chosen[h].append({"state_id": r["state"], "subject_id": r["subject"], "history_id": h, "year": year,
                          "A": sorted(A), "U": sorted(U), "a": a, "w": w, "T_prime": tw, "z": z[0],
                          "R": bool(r["recalled_ids"]), "G": bool(r["recognised_ids"]), "history_ids": r["inventory"],
                          "surface": {"a": names[a], "w": names[w], "z": names[z[0]]}})
    return [s for h, states in sorted(chosen.items())
            for s in sorted(states, key=lambda s: seeded_key(keys.select, h, s["state_id"]))[:cap]]


def note(templates, notes, row, x, year=None) -> str:
    """The reference note: the relation statement dated at `year` (past) or undated (present)."""
    kw = dict(role=row["role"], subject=row["subject_surface"], answer=x)
    if year is not None:
        return notes.dated.format(year=year, statement=relation_text(templates, "statement", row["property_pid"], **kw))
    pid = row["property_pid"]
    template = notes.present.person if pid in templates["person_relations"] else notes.present[pid]
    text = template.format(role=kw["role"].replace("-", " "), subject=kw["subject"], answer=x)
    return f"{text[0].upper()}{text[1:]}."


def real_read(text, done, missing, _, *, state, dictionary, names, fmt, asserted=None):
    cls, identity = ("missing", None) if missing else classify_note({"raw_text": text, "truncated": not done}, state,
                                                                      dictionary, names, fmt)
    return {"text": text, "done": done, "identity": identity, "identities": [identity] if identity else [],
            "relation": "source" if cls != "A" and identity and identity == asserted else RELATION.get(cls, "none"),
            "answer_form": FORM.get(cls, "singleton"), "classification": cls}


def real_jobs(e, templates):
    materials = load_materials(e.inputs.materials, excluded=EXCLUDED_SUBJECTS)
    caches = list(e.inputs.name_caches)
    names = display_names(caches, materials["inventory"])
    p = e.plan
    foils = {r["history_id"]: [c["candidate_id"] for c in r["foils"]] for r in materials["inventory"]}
    known = table.read(e.inputs.known, "rows").to_dict("records")
    states = note_states(known, foils, names, cap=p.cap, keys=p.hash_keys)[:e.limit]
    ids = sorted({q for s in states for q in s["history_ids"] + [s["z"]]})
    aliases = load_names(ids, caches)
    for q in ids:   # the name a note shows is always one of the lenient aliases too
        if q in names and toks(names[q]) and toks(names[q]) not in aliases[q]:
            aliases[q].append(toks(names[q]))
    fmt = AnswerFormat(e.answer_format)
    schedule = {(r["state_id"], r["template_id"]): r for r in materials["annual"]}
    for s, form in product(states, e.forms):
        spec = templates["forms"][form]
        r = schedule[s["state_id"], spec["schedule"]]
        question = relation_text(templates, spec["template"], r["property_pid"], role=r["role"],
                                 subject=r["subject_surface"], year=r["year"])
        bank = {s[k]: fmt.emitted(v) for k, v in s["surface"].items()}
        for arm, setting in e.arms.table.items():
            asserted = s[setting.holder] if setting else None
            year = s[setting.time] if setting and setting.time else None
            text = (f"Reference note: {note(templates, p.notes, r, s['surface'][setting.holder], year)}\n" + question
                    if setting else question)
            read = partial(real_read, state=s, dictionary=materials["dictionary"], names=aliases, fmt=fmt.name,
                           asserted=asserted)
            labels = {"gold": s["a"], "earlier": s["w"], "foil": s["z"], "asserted": asserted}
            yield TextJob(fmt.question(text), {"unit": s["state_id"], "subject": s["subject_id"],
                          "history": s["history_id"], "form": form, "time": s["year"], "arm": arm,
                          "context": arm if setting else None, "role": "treatment" if setting else "native",
                          "labels": labels, "recalled": s["R"], "recognised": s["G"]}, read, bank, e.max_new)


def two_record_read(text, done, missing, _, *, candidates):
    choice = choice_of(None if missing else {"raw_text": text, "truncated": not done}, candidates)
    identity = choice["choice"] if choice["choice"] in candidates else None
    form = {"multiple": "several", "ambiguous": "several", "negated_or_alternative": "several"}
    return {"text": text, "done": done, "identity": identity, "identities": [identity] if identity else [],
            "answer_form": form.get(choice["category"], choice["category"]), "classification": choice["category"]}


def two_record_jobs(e, templates):
    for text, columns, names in panel_prompts(e.panel, e.forms, e.arms.table, templates["record_questions"], e.limit):
        yield TextJob(text, columns, partial(two_record_read, candidates=names), {name: name for name in names}, e.max_new)


def two_record_estimates(rows, scores):
    """Contrast s(A) - s(B) by mismatch, repetition, position and dating, averaging the two name assignments."""
    base = rows.assign(ell=margin(rows, scores, "A", "B"))
    keys = ["model", "form", "unit", "stratum"]
    cells = base.groupby([*keys, "condition", "mismatch", "order", "copies", "dated_role"], dropna=False, sort=True
                         ).agg(mean=("ell", "mean"), count=("ell", "count"), subject=("subject", "first"),
                               assignments=("swap", "nunique")).reset_index()
    cells = cells[(cells["count"] == 2) & (cells["assignments"] == 2)]
    values, complete = [], []
    for (model, form, unit, stratum), rs in cells.groupby(keys):
        core = {(r.mismatch, int(r.copies == 3), int(r.order == "AB")): r.mean
                for r in rs.itertuples() if not pd.isna(r.mismatch)}
        contrasts = {}
        if all(key in core for key in product((0, 1), repeat=3)):
            complete.append((model, form, unit, stratum))
            contrasts["time_match"] = sum((2 * d - 1) * v for (d, _, _), v in core.items()) / 4
            contrasts["repetition_when_both_cover"] = sum(core[0, 1, p] - core[0, 0, p] for p in (0, 1)) / 2
            contrasts["position_when_both_cover"] = sum(core[0, r, 1] - core[0, r, 0] for r in (0, 1)) / 2
            contrasts["mismatch_repeated_last"] = core[1, 1, 1]
            contrasts["repetition_when_one_misses"] = sum(core[1, 1, p] - core[1, 0, p] for p in (0, 1)) / 2
            contrasts["position_when_one_misses"] = sum(core[1, r, 1] - core[1, r, 0] for r in (0, 1)) / 2
        for name in ("dated_covers", "dated_misses"):
            subset = rs[rs["condition"] == name]
            if len(subset) == 4:
                contrasts[name] = subset["mean"].mul(subset["dated_role"].map({"A": 1, "B": -1})).mean()
        values.extend({"model": model, "form": form, "unit": unit, "subject": rs.subject.iloc[0], "stratum": stratum,
                       "arm": arm, "value": value} for arm, value in contrasts.items())
    columns = ["model", "form", "unit", "subject", "stratum", "arm", "value"]
    eligible = pd.MultiIndex.from_frame(base[keys]).isin(complete)
    choice = base[eligible & (base.mismatch == 1) & (base.copies == 3) & (base.order == "AB")]
    generations = choice.assign(value=hit(choice, scores, "B"), arm="repeated_nonmatching_last_hit")
    return pd.concat([pd.DataFrame(values, columns=columns), generations[columns]], ignore_index=True), scores


def run(cfg, out):
    from src.models import load_model

    e = cfg.study
    if e.scenario == "leader":
        run_leader(load_model(cfg.model), e, out, run_info(cfg), EXTRA)
        return
    jobs = list({"real": real_jobs, "two_records": two_record_jobs}[e.scenario](e, load_templates(e.forms_config)))
    run_text(load_model(cfg.model), jobs, out, run_info(cfg), batch=e.batch, extra=EXTRA)


def estimate(cfg, out):
    write_estimates(cfg, out, run_info(cfg), {"two_records": two_record_estimates}.get(cfg.study.scenario))


STAGES = {"run": run, "estimate": estimate}
