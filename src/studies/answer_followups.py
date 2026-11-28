"""Time-cue answers and holder support after a same-relation subject swap."""
from collections import defaultdict
from functools import partial
from pathlib import Path
import random

from src.core import table
from src.core.answer import Reader
from src.core.answer.classify import score_support
from src.core.answer.parse import toks
from src.core.answer.resolve import Resolver, name_surfaces
from src.data.history import identity_names, read_support
from src.data.prompts import AnswerFormat, OFFSETS, form_spec, form_text, load_templates, relation_text
from src.study.plans import first_subjects, identity_dictionary, inventory, name_table, schedule
from src.studies.answer_formats import saved_answers
from src.studies.answers import EXTRA, common, read_annual, support_score_records
from src.study.runner import run_info
from src.study.text import TextJob, run_text
from src.utils.formats import read_json, read_jsonl
from src.utils.hashing import seeded_int


def _name_keys(ids, catalog):
    full, surnames = set(), set()
    for q in ids:
        c = catalog.get(q, {})
        for s in [c.get("canonical") or "", *c.get("aliases", [])]:
            ts = tuple(toks(s))
            if ts:
                full.add(ts)
                if len(ts[-1]) >= 3:
                    surnames.add(ts[-1])
    return full, surnames


def subject_profiles(support, catalog, person_pids):
    holders = defaultdict(set)
    for h in support.values():
        holders[h.subject_id].update(h.holders)
    people = {q for h in support.values() if h.property_pid in person_pids for q in h.holders}
    return {s: (ids, _name_keys(ids, catalog)[0], _name_keys(ids & people, catalog)[1]) for s, ids in holders.items()}


def mismatch_draw(model_key, history_id, support, catalog, years, profiles, person_pids):
    """Seeded same-relation draw with disjoint holders and name surfaces and complete year coverage."""
    home = support[history_id]
    home_ids, years = set(home.holders), set(years)
    full, surnames = _name_keys(home_ids, catalog)
    if home.property_pid not in person_pids:
        surnames = set()
    eligible = []
    for h, other in sorted(support.items()):
        if other.property_pid != home.property_pid or other.subject_id == home.subject_id:
            continue
        ids, other_full, other_surnames = profiles[other.subject_id]
        if home_ids.isdisjoint(ids) and full.isdisjoint(other_full) and surnames.isdisjoint(other_surnames) and years <= other.years.keys():
            eligible.append(h)
    seed = seeded_int(20261110, model_key, history_id, "mismatch", digits=64)
    return random.Random(seed).choice(eligible) if eligible else None


def _covers(span, y):
    return (span.get("start") is None or span["start"] <= y) and (span.get("end") is None or span["end"] >= y)


def holder_flags(history, window) -> dict:
    years = list(range(min(window), max(window) + 1))
    lo, hi = years[0], years[-1]
    spans = {q: history.intervals.get(q, []) for q in history.holders}
    counts = {q: sum(any(_covers(s, y) for s in ss) for y in years) for q, ss in spans.items()}
    clipped = {q: [(max(s["start"] if s.get("start") is not None else lo, lo),
                    min(s["end"] if s.get("end") is not None else hi, hi))
                   for s in ss if (s.get("start") is None or s["start"] <= hi) and (s.get("end") is None or s["end"] >= lo)]
               for q, ss in spans.items()}
    recent = {q: max(((b, a) for a, b in c), default=None) for q, c in clipped.items()}
    first = {q: min(c, default=None) for q, c in clipped.items()}
    latest = max((v for v in recent.values() if v is not None), default=None)
    earliest = min((v for v in first.values() if v is not None), default=None)
    longest = max(counts.values(), default=0)
    out = {}
    for q, ss in spans.items():
        known = bool(ss)
        out[q] = {"is_latest": bool(clipped[q]) and recent[q] == latest if known else None,
                  "is_first": bool(clipped[q]) and first[q] == earliest if known else None,
                  "is_longest_tenure": bool(clipped[q]) and counts[q] == longest if known else None,
                  "tenure_years_in_coverage": counts[q] if known else None,
                  "left_censored": any(s.get("start") is None or s["start"] <= lo for s in ss),
                  "right_censored": any(s.get("end") is None or s["end"] >= hi for s in ss),
                  "missing_reason": None if known else "no_tenure_interval"}
    return out


def _schedule(e):
    out = {}
    for r in read_jsonl(e.inputs.layer1):
        out["layer1:" + r["fact_id"]] = {"history_id": "layer1:" + r["fact_id"], "subject_id": r["subject_qid"],
                                         "property_pid": r["property_pid"], "subject_surface": r["subject_label"],
                                         "role": r["property_label"]}
    for d in e.inputs.materials:
        for r in read_jsonl(Path(d) / "annual-schedule.jsonl"):
            if r["template_id"] == "P1":
                out[r["history_id"]] = {k: r[k] for k in ("history_id", "subject_id", "property_pid", "subject_surface", "role")}
    return out


def _cue_prompts_from_schedule(pool, support, forms, limit):
    """Build cue prompts directly from the person year-last schedule when no external plan files are passed."""
    rows = first_subjects(list(pool.values()), limit)
    prompts = []
    for r in rows:
        y = int(r["year"])
        h = support.get(r["history_id"])
        if h is None:
            continue
        ys = set(h.years)
        for form in forms:
            if form in ("digit", "words"):
                sp = form_spec(form, y)
            elif form in ("F1a", "F1b", "F2"):
                sign = -1 if form == "F1a" else 1
                off = next((k for k in OFFSETS if y + sign * k in ys), None)
                if off is None:
                    continue
                sp = form_spec(form, y + sign * off, off)
            else:
                continue
            prompts.append({"id": f"{r['state_id']}:{form}", "subject_id": r["subject_id"],
                            "source_id": r["state_id"], "spec": sp})
    return prompts


def cue_jobs(e, support):
    """One job per cue question (from plans if given and present, else built from the materials schedule), read
    against the history at the year the cue resolves to; time_expr is the year the question writes."""
    templates = load_templates(e.forms_config)
    paths = list(e.inputs.materials)
    pool = {r["state_id"]: r for r in schedule(paths, "P1") if r["property_pid"] in templates["person_relations"]}
    plan_paths = [Path(p) for p in (e.inputs.get("plans") or ()) if p and Path(p).is_file()]
    if plan_paths:
        prompts = {}
        for path in plan_paths:
            plan = read_json(path)
            prompts.update({p["id"]: p for p in plan["prompts"]
                            if p["spec"]["form"] in e.forms and p["id"] not in plan.get("exclude", {})})
        prompts = first_subjects(list(prompts.values()), e.limit)
    else:
        prompts = _cue_prompts_from_schedule(pool, support, list(e.forms), e.limit)
    names = name_table({pool[p["source_id"]]["history_id"] for p in prompts}, inventory(paths), list(e.inputs.name_caches))
    reader = Reader(identity_dictionary(paths), Resolver(names))
    for p in prompts:
        r, spec = pool[p["source_id"]], p["spec"]
        year, h = spec["resolved_year"], support[r["history_id"]]
        app = h.applicability(year, e.tier)
        gold = app["applicable_ids"]
        columns = common({**r, "year": year, "prompt_id": p["id"], "state_id": f"{r['history_id']}:{year}"},
                         spec["form"], "cue")
        text = form_text(r, spec)[0]
        columns.update(applicable=gold, labels={"gold": gold[0]} if len(gold) == 1 else {}, prompt=text,
                       time_expr=None if spec["literal_year"] is None else str(spec["literal_year"]))
        read = partial(read_annual, row={**r, "year": year}, reader=reader, history=h, app=app, fmt="default",
                       taxonomy=None, planning=None)
        yield TextJob(text, columns, read, max_new=e.max_new)


def cues(cfg, out):
    from src.models import load_model

    e = cfg.study
    jobs = list(cue_jobs(e, read_support(e.inputs.support)))
    run_text(load_model(cfg.model), jobs, out, run_info(cfg) | {"study": "answers"}, batch=e.batch, extra=EXTRA)


def subject_swap(cfg, out):
    """Per history with dated census answers: the undated question about its own subject and about a mismatched
    subject (seeded uniform draw among other subjects' histories of the relation), and every dated question about the
    mismatched subject; the holder surface scores of each, with the saved answers' outside names as candidates."""
    from src.models import load_model

    e = cfg.study
    source = saved_answers(e.inputs.known)
    dated, undated = defaultdict(list), {}
    for r in source:
        if r.get("state_kind") != "annual" or r.get("excluded"):
            continue
        if r["form"] == e.forms.dated and r.get("primary_applicable") is not None:
            dated[r["history"]].append(r)
        elif r["form"] == e.forms.undated:
            undated.setdefault(r["history"], r)
    support = read_support(e.inputs.support)
    templates = load_templates(e.forms_config)
    people = set(templates["person_relations"])
    labels = {q: name for h in support.values() for q, name in h.labels.items()}
    catalog = name_surfaces(set(labels), list(e.inputs.name_caches), fallback=identity_names(support), labels=labels)
    profiles = subject_profiles(support, catalog, people)
    sched = _schedule(e)
    fmt, model = AnswerFormat(e.answer_format), load_model(cfg.model)
    rows, scores = [], []
    meta = {**run_info(cfg), "study": "answers", "question": "base"}
    for h in sorted(dated)[:e.limit]:
        native = dated[h]
        other = mismatch_draw(e.draw_key or cfg.model.name, h, support, catalog,
                              (r["time"] for r in native), profiles, people)
        u = f"{h}:undated"
        jobs, pending = [], []
        hist = support[h]
        flags = holder_flags(hist, tuple(e.window))

        def visit(uid, prompt_history, form, year, gold=(), uncertain=(), extra=()):
            arm = "native" if prompt_history == h else "mismatch"
            r = {"unit": uid, "history": h, "subject": hist.subject_id, "form": form, "time": year,
                 "arm": arm, "role": "native" if arm == "native" else "treatment", "source": prompt_history,
                 "row": len(rows), "labels": {"gold": gold[0]} if len(gold) == 1 else {},
                 "applicable": list(gold), "uncertain": list(uncertain), "holder_flags": flags}
            if prompt_history is None:
                rows.append({**meta, **r, "missing": "no_eligible_same_relation_disjoint_coverage_mismatch"})
                return
            entry = sched[prompt_history]
            spec = templates["forms"][form]
            question = relation_text(templates, spec["template"], entry["property_pid"],
                                     role=entry["role"], subject=entry["subject_surface"], year=year)
            saved = (undated.get(prompt_history) or {}) if year is None else {}
            r.update(prompt=fmt.question(question), text=saved.get("text"), done=saved.get("done"))
            rows.append({**meta, **r})
            s = {"raw_text": saved.get("text") or "", "technical_missing": False, "truncated": False,
                 "inventory": list(hist.holders), "G": gold, "U": uncertain, "endorsed_ids": list(extra)}
            jobs.append((s, model.tokenize(r["prompt"]), [*hist.holders, *sorted(set(extra) - set(hist.holders))]))
            pending.append(r["row"])

        outsiders = {q for k in (h, other) for q in (undated.get(k, {}).get("identities") or [])}
        visit(u, h, e.forms.undated, None, extra=outsiders)
        visit(u, other, e.forms.undated, None, extra=outsiders)
        for r in native:
            visit(r["state"], other, e.forms.dated, int(r["time"]), r.get("primary_applicable") or (),
                  r.get("uncertain") or ())
        score_support(model, jobs, catalog, fmt.emitted, rows_per_batch=e.rows_per_batch)
        for row_id, (r, _, _) in zip(pending, jobs):
            scores += support_score_records(row_id, r["support_surfaces"], r["emitted"])
    table.write(out / "rows.jsonl", rows, "rows", EXTRA | {"holder_flags": dict})
    table.write(out / "scores.jsonl", scores, "scores")


STAGES = {"cues": cues, "subject_swap": subject_swap}
