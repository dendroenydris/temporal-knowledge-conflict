"""Native census and planning answers, holder support scores, and handover displacement curves."""
from collections import defaultdict
from functools import partial
from math import ceil, floor, isfinite, log10
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from src.reanalysis.answer_inputs import answer_class
from src.core import table
from src.core.known import applicability, completed_answer
from src.core.answer import Answer, FORMS, Reader, relation
from src.core.answer.classify import MentionParser, classify_conflict, logsumexp, score_support
from src.core.answer.parse import extract_answer, parse_recall
from src.core.answer.resolve import Resolver, load_names, name_surfaces
from src.core.stats import where
from src.data.excluded_subjects import EXCLUDED_SUBJECTS
from src.data.history import identity_names, memberships, read_support
from src.data.materials import load_materials
from src.data.prompts import AnswerFormat, load_templates, relation_text
from src.data.rebound import valid_recognition
from src.study.plans import first_subjects, identity_dictionary, inventory, name_table, schedule
from src.study.runner import run_info
from src.study.units import final_dated_answers
from src.study.text import TextJob, run_text, write_estimates
from src.utils.formats import read_json, write_jsonl

EXTRA = {
    "state_kind": str, "prompt": str, "property": str, "state": str, "category": str, "tier": str, "applicable": list,
    "uncertain": list, "evaluable": bool, "planning_category": str, "planning_identity": str, "planning_gold": str,
    "planning_applicable": list, "presentation_class": str, "endorsed": list, "primary_applicable": list,
    "primary_uncertain": list,
    "technical": bool, "holder_count": int, "inventory": list, "K_world": str, "K_recall": str, "recalled_count": int,
    "handover_distance": float, "assertion_true": bool, "matched_prompt": str, "asserted": str, "p_yes": float,
    "wording": str, "year_role": str, "requested_year": int, "target_ids": list, "target_size": int,
    "competitor": str, "wording_stratum": str,
    "recalled_ids": list, "recognised_ids": list, "recall_available": bool, "excluded": bool,
}


def read_annual(text, done, missing, _, *, row, reader, history, app, fmt, taxonomy, planning):
    """Read the answer, its optional primary-tier and planning labels, and any landing year."""
    def classify(resolver, holders, applicability, source):
        return resolver.classify(text, done, holders, applicability=applicability, subject=source.get("subject_surface"),
                                 answer_format=fmt, technical_missing=bool(missing))

    lab = classify(reader, history.holders, app, row)
    ids = tuple(lab["identity_ids"])
    answer = Answer(text, done, ids[0] if len(ids) == 1 else None, ids,
                    FORMS.get(lab["form"], lab["form"]), lab["tier"])
    out = {**answer.columns(), "relation": relation(lab["category"]), "category": lab["category"], "tier": lab["tier"]}
    if taxonomy and app is not None:
        parser, member, conflict_reader = taxonomy
        primary = history.applicability(row["year"], "primary")
        primary_label = classify(conflict_reader, history.holders, primary, row)
        answer_text = extract_answer(text, fmt) if fmt == "answer_tag" else text
        c = classify_conflict({**row, "applicability": primary},
                              {**primary_label, "raw_text": answer_text, "technical_missing": bool(missing)},
                              parser, history, member)
        out.update(presentation_class=c["presentation_class"], endorsed=c["endorsed_ids"],
                   primary_applicable=c["G"], primary_uncertain=c["U"],
                   technical=c["technical"], handover_distance=c["handover_distance"])
    if planning:
        p, preader, holders = planning
        pa = classify(preader, holders, p["applicability"], p)
        out.update(planning_category=pa["category"], planning_gold=p.get("gold_id"), planning_applicable=p["applicability"]["applicable_ids"],
                   planning_identity=next(iter(pa["identity_ids"]), None))
    if out["relation"] == "other_holder" and app is not None:
        valid = [y for y in history.years
                 if answer.identity in history.applicability(y, app.get("tier", "incumbent"))["applicable_ids"]]
        if valid:
            out["landing_time"] = min(valid, key=lambda y: (abs(y - row["year"]), y))
    return out


def read_recall(text, done, missing, _, *, dictionary, holders):
    """The history's holders a recall list names."""
    parsed = parse_recall(text, dictionary, set(holders), truncated=not done, technical_missing=bool(missing))
    ids = sorted((set(parsed.get("recalled_ids", [])) | set(parsed.get("outside_history_ids", []))) & set(holders))
    return {"text": text, "done": done, "identities": ids, "recall_available": not parsed["unavailable"]}


def read_verification(text, done, missing, scores, *, fmt):
    """The Yes/No answer and P(Yes) of the two scored continuations."""
    answer = (extract_answer(text, fmt) or "").strip().casefold()
    return {"text": text, "done": done, "identity": {"yes": "Yes", "no": "No"}.get(answer),
            "p_yes": float(expit(scores["Yes"] - scores["No"])) if scores and not missing else None}


def common(row, form, kind):
    return {"unit": row["prompt_id"], "subject": row["subject_id"], "history": row["history_id"],
            "time": row.get("year"), "form": form, "state": row.get("state_id"), "split": row.get("split"),
            "state_kind": kind, "property": row.get("property_pid"), "excluded": row["subject_id"] in EXCLUDED_SUBJECTS}


def world_bin(k):
    return str(k) if k < 3 else "3-4" if k <= 4 else ">=5"


def planning_inputs(paths, caches, limit):
    """Load planning questions by prompt id, their reader, and holders per history."""
    paths = list(paths)
    rows = schedule(paths, "P1")
    if limit is not None and not isinstance(limit, int):
        rows = [r for r in rows if r["state_id"] in limit]
    else:
        rows = first_subjects(rows, limit)
    by_id = {r["prompt_id"]: r for r in rows}
    inv = inventory(paths)
    holders = {h: [c["candidate_id"] for c in i["historical"]] for h, i in inv.items()}
    names = name_table({r["history_id"] for r in by_id.values()}, inv, caches)
    return by_id, Reader(identity_dictionary(paths), Resolver(names)), holders


def annual_jobs(e, materials, support, templates, *, final_answers=None):
    """The jobs of the census forms, then the planning questions no census question covers."""
    caches = list(e.inputs.name_caches)
    dictionary = read_json(e.inputs.dictionary)
    holders = {q for s in materials["annual"] for q in support[s["history_id"]].holders}
    reader = Reader(dictionary, Resolver(load_names(holders, caches)))
    pending, preader, pholders = (planning_inputs(e.inputs.planning, caches, e.limit)
                                 if e.inputs.planning else ({}, None, {}))
    member, conflict_caches = memberships(support), list(e.inputs.conflict_names)
    taxonomy = (MentionParser(load_names(member, conflict_caches, fallback=identity_names(support))),
                member, Reader(dictionary, Resolver(load_names(holders, conflict_caches))))
    inv = {i["history_id"]: {c["candidate_id"]: c["canonical"] for c in i["historical"] + i["foils"]}
           for i in materials["inventory"]}
    fmt = AnswerFormat(e.answer_format)
    rows = defaultdict(list)
    for kind in ("annual", "recall", "recognition"):
        for r in materials[kind]:
            rows[kind, r["template_id"]].append(r)
    jobs = []
    for form in e.forms:
        spec = templates["forms"][form]
        recorded = spec["schedule"]
        kind = {"recall": "recall", "recognition": "verify"}.get(recorded, "annual")
        for r in rows["recognition" if kind == "verify" else kind, recorded]:
            h = r["history_id"]
            history = support[h]
            columns = common(r, form, kind)
            columns["inventory"] = list(history.holders)
            if not spec["dated"]:
                columns["time"] = None
            values = {"role": r.get("role", ""), "subject": r.get("subject_surface"), "year": r.get("year")}
            if kind == "recall":
                read = partial(read_recall, dictionary=dictionary, holders=history.holders)
                jobs.append(TextJob(r["text"], columns, read, max_new=e.max_new.recall))
                continue
            if kind == "verify":
                columns.update(assertion_true=r["assertion_true"], matched_prompt=r["matched_prompt_id"],
                               asserted=r["candidate_id"])
                jobs.append(TextJob(fmt.question(r["text"]), columns, partial(read_verification, fmt=fmt.name),
                                    {x: fmt.emitted(x) for x in ("Yes", "No")}, e.max_new.annual))
                continue
            app = history.applicability(r["year"], e.tier) if spec["dated"] else None
            label = pending.pop(r["prompt_id"], None) if form == e.planning_form else None
            plan = (label, preader, pholders[h]) if label is not None else None
            read = partial(read_annual, row=r, reader=reader, history=history, app=app, fmt=fmt.name,
                           taxonomy=None if columns["excluded"] else taxonomy, planning=plan)
            gold = app["applicable_ids"] if app else []
            columns.update(applicable=gold, uncertain=app["uncertain_ids"] if app else [],
                           evaluable=app["evaluable"] if app else False, labels={"gold": gold[0]} if len(gold) == 1 else {},
                           K_world=world_bin(len(history.holders)), holder_count=len(history.holders))
            question = relation_text(templates, spec["template"], r["property_pid"], **values)
            bank = {q: fmt.emitted(x) for q, x in inv.get(h, {}).items()}
            jobs.append(TextJob(fmt.question(question), columns, read, bank, e.max_new.annual))
    for r in pending.values():
        h, app = r["history_id"], r["applicability"]
        ids = app["applicable_ids"]
        read = partial(read_annual, row=r, reader=preader, history=support[h], app=app, fmt=fmt.name, taxonomy=None,
                       planning=(r, preader, pholders[h]))
        columns = common(r, e.planning_form, "planning") | {"applicable": ids,
                    "labels": {"gold": ids[0]} if len(ids) == 1 else {}}
        jobs.append(TextJob(fmt.question(r["text"]), columns, read, max_new=e.max_new.annual))
    if e.get("wordings"):
        person = [r for r in rows["annual", "P1"] if r["property_pid"] in templates["person_relations"]]
        jobs.extend(wording_jobs(e, person, support, inv, reader, taxonomy, fmt, final_answers))
    for job in jobs:
        job.columns["prompt"] = job.prompt
    return jobs


def placebo_year(history, requested, targets, *, min_year_gap, min_tenure_gap):
    """Farthest documented singleton year away from the request and all target tenures."""
    if min_year_gap < 1 or min_tenure_gap < 1:
        raise ValueError("placebo distances must be positive")
    targets = set(targets)
    if not targets:
        return None
    profiles = {y: history.applicability(y, "incumbent") for y in history.years}
    exposed = [y for y, a in profiles.items() if targets.intersection(a["applicable_ids"] + a["uncertain_ids"])]
    def tenure_distance(y):
        return min((abs(y - t) for t in exposed), default=0)
    eligible = [y for y, app in profiles.items() if abs(y - requested) >= min_year_gap
                and tenure_distance(y) >= min_tenure_gap and len(history.applicability(y)["applicable_ids"]) == 1
                and not app["uncertain_ids"] and not targets.intersection(app["applicable_ids"])]
    return min(eligible, key=lambda y: (-tenure_distance(y), -abs(y - requested), y), default=None)


def wording_jobs(e, annual, support, inventory, reader, taxonomy, fmt, final_answers=None):
    """A full fresh-wording panel and a date-matched placebo panel on the same histories."""
    specs = list(e.wordings)
    names = [s.name for s in specs]
    if len(set(names)) != len(names) or set(names) & set(e.forms):
        raise ValueError("dated wordings need distinct names, separate from the standard forms")
    for spec in specs:
        if not all("{" + k + "}" in spec.text for k in ("year", "subject", "role")):
            raise ValueError(f"{spec.name}: dated wordings need year, subject and role placeholders")
    pc = e.placebo
    if pc.reference and pc.reference not in names:
        raise ValueError("the placebo reference must name a configured fresh wording")
    archive, witnesses = {}, defaultdict(set)
    if final_answers is not None:
        archive = final_answers["P1"]
        for bank in final_answers.values():
            for a in bank.values():
                if a["category"] == "correct" and not a["missing"]:
                    for g in set(a["native_ids"]) & set(a["valid_ids"]):
                        witnesses[a["history_id"], g].add(a["year"])

    for r in annual:
        h, sid, year = r["history_id"], r["state_id"], r["year"]
        history, values = support[h], inventory.get(h, {})
        if r["subject_id"] in EXCLUDED_SUBJECTS:
            continue
        targets = history.applicability(year)["applicable_ids"]
        paired_year = None
        a = archive.get(sid, {})
        selected = a.get("category") == "wrong_period" and not a.get("missing") and a.get("valid_ids") == targets
        if pc.enabled and (final_answers is None or selected):
            paired_year = placebo_year(history, year, targets, min_year_gap=pc.min_year_gap,
                                       min_tenure_gap=pc.min_tenure_gap)
        stratum = ("produced_elsewhere" if any(witnesses[h, g] - {year} for g in targets) else "not_elicited") if selected else None
        bank = {q: fmt.emitted(x) for q, x in values.items()}
        for spec in specs:
            for side, y in (("requested", year), ("placebo", paired_year)):
                if y is None:
                    continue
                actual = history.applicability(y, e.tier)
                prompt_row = {**r, "year": y}
                q = spec.text.format(role=r["role"], subject=r["subject_surface"], year=y)
                cols = common(prompt_row, spec.name, "wording" if side == "requested" else "placebo")
                cols.update(unit=f"{sid}:wording:{spec.name}:{side}", time=y, year_role=side, wording=spec.name,
                            requested_year=year, target_ids=targets, target_size=len(targets),
                            competitor=(history.applicability(y)["applicable_ids"] or [None])[0] if side == "placebo" else None,
                            wording_stratum=stratum, applicable=actual["applicable_ids"], uncertain=actual["uncertain_ids"],
                            evaluable=actual["evaluable"], labels={"gold": actual["applicable_ids"][0]}
                            if len(actual["applicable_ids"]) == 1 else {})
                read = partial(read_annual, row=prompt_row, reader=reader, history=history, app=actual, fmt=fmt.name,
                               taxonomy=taxonomy, planning=None)
                yield TextJob(fmt.question(q), cols, read, bank, e.max_new.annual)


def wording_outcomes(rows, scores, cfg):
    mask = rows["state_kind"].isin(("wording", "placebo"))
    n = rows[mask].copy()
    n["target_hit"] = [float(len(ids) == 1 and ids[0] in target) if not tech and not m else np.nan
                       for ids, target, tech, m in zip(n["endorsed"], n["target_ids"], n["technical"], n["missing"])]
    rows["target_hit"] = n["target_hit"].reindex(rows.index)
    index = ["model", "state", "wording"]
    d = n.pivot(index=index, columns="year_role", values="target_hit")
    if {"requested", "placebo"} <= set(d):
        d["requested_minus_placebo"] = d["requested"] - d["placebo"]
        if cfg.study.placebo.reference:
            ref = d.xs(cfg.study.placebo.reference, level="wording")["requested_minus_placebo"]
            d["wording_increment"] = d["requested_minus_placebo"] - ref.reindex(d.index.droplevel("wording")).to_numpy()
        else:
            d["wording_increment"] = np.nan
        rows = rows.merge(d[["requested_minus_placebo", "wording_increment"]], on=index, how="left")
    else:
        rows = rows.assign(requested_minus_placebo=np.nan, wording_increment=np.nan)
    return rows, scores


def witnesses(rows, material, support, thresholds, tier):
    """Per dated row: the recall-list size and K_recall bin, the applicable holders the recall list names
    (recalled_ids; None without a list) and those recognised (the true statement's P(Yes) and its foil's within the
    thresholds, valid recognition pairs only)."""
    recall = {r["history"]: r["identities"] for r in rows if r["state_kind"] == "recall" and r["recall_available"]}
    verification = {r["unit"]: r for r in rows if r["state_kind"] == "verify"}
    app = {r["state_id"]: support[r["history_id"]].applicability(r["year"], tier)
           for r in material["annual"] if r["template_id"] == "P0"}
    holders = {r["history_id"]: support[r["history_id"]].holders for r in material["recognition"]}
    recognised = {}
    for r in valid_recognition(material["recognition"], app, holders):
        if not r["assertion_true"]:
            continue
        yes, foil = (verification.get(k, {}).get("p_yes") for k in (r["prompt_id"], r["matched_prompt_id"]))
        if yes is not None and foil is not None and yes >= thresholds.yes_at_least and foil <= thresholds.foil_yes_at_most:
            recognised.setdefault(r["state_id"], set()).add(r["candidate_id"])
    for r in rows:
        if r["state_kind"] not in ("annual", "planning") or r["time"] is None:
            continue
        gold = set(r["applicable"])
        rec = recall.get(r["history"])
        k = len(rec) if rec is not None else None
        r["recalled_count"] = k
        r["K_recall"] = "unavailable" if k is None else str(k) if k < 2 else ">=2"
        r["recalled_ids"] = sorted(gold.intersection(rec)) if rec is not None else None
        r["recognised_ids"] = sorted(gold.intersection(recognised.get(r["state"], set())))


def support_scores(model, rows, support, e):
    """Scores of every alias of each holder of the history after each dated census question (kind surface), their
    logsumexp per holder (kind holder) and of the answer as emitted (kind emitted)."""
    dated = [r for r in rows if r["state_kind"] == "annual" and r["time"] is not None
             and completed_answer(r) and r["text"] and not r["excluded"]]
    ids = {q for r in dated for q in r["inventory"]}
    labels = {q: x for h in support.values() for q, x in h.labels.items()}
    catalog = name_surfaces(ids, list(e.inputs.catalog_names), fallback=identity_names(support), labels=labels)
    fmt = AnswerFormat(e.answer_format)
    out = []
    for start in range(0, len(dated), e.batch):
        part = dated[start:start + e.batch]
        jobs = [({"raw_text": r["text"], "truncated": not r["done"], "technical_missing": False},
                 model.tokenize(r["prompt"]), r["inventory"]) for r in part]
        score_support(model, jobs, catalog, fmt.emitted, rows_per_batch=1024)
        for r, (x, _, _) in zip(part, jobs):
            if x["emitted"] is not None:
                out += support_score_records(r["row"], x["support_surfaces"], x["emitted"])
    return out


def support_score_records(row_id, surfaces, emitted):
    out = []
    for q, bank in surfaces.items():
        out += [{"row": row_id, "candidate": q, "kind": "surface", "versus": s["surface"],
                 "roles": "collision" if s["collision_ids"] else "canonical" if s["canonical"] else None,
                 "value": s["score"]} for s in bank]
        if bank:
            total = logsumexp(s["score"] for s in bank)
            if total is not None:
                out.append({"row": row_id, "candidate": q, "kind": "holder", "value": total})
    if emitted:
        out.append({"row": row_id, "candidate": "emitted", "kind": "emitted", "value": emitted["score"]})
    return out


@where
def dated_annual(rows):
    return rows["state_kind"].eq("annual") & rows["time"].notna()


@where
def census(rows):
    return dated_annual(rows) & ~rows["excluded"].eq(True)


@where
def census_first(rows):
    return census(rows) & rows["form"].eq("year_first")


@where
def valid_first(rows):
    """Year-first census rows whose year has a valid holder."""
    return census_first(rows) & rows["valid_applicable"].str.len().gt(0)


@where
def valid_history(rows):
    """One row per history with a valid_first row."""
    keep = valid_first(rows)
    return keep & ~rows[keep].duplicated(["model", "form", "history"]).reindex(rows.index, fill_value=True)


@where
def valid_history_with_views(rows):
    return valid_history(rows) & rows["popularity"].notna()


def value_count_rows(rows, scores, views, person_relations, *, tier):
    """Add history span, log10 median daily views (2022), and the uniform wrong-period guess rate."""
    first = rows[census_first(rows)]
    years = first.groupby(["model", "history"])["time"].agg(["min", "max"])
    span = (years["max"] - years["min"] + 1).to_dict()
    frame = pd.read_csv(views).dropna(subset=["median_daily_views_2022"])
    popularity = {q: log10(v) for q, v in zip(frame["subject_id"], frame["median_daily_views_2022"]) if v > 0}
    rows = rows.assign(history_years=[span.get((m, h)) for m, h in zip(rows["model"], rows["history"])],
                       popularity=rows["subject"].map(popularity))
    records = rows.to_dict("records")
    rows["valid_applicable"] = [applicability(r, tier) for r in records]
    rows["valid_category"] = [answer_class(r, tier) for r in records]
    cardinality = rows["valid_applicable"].str.len().clip(upper=2)
    rows["primary_cardinality"] = cardinality.map({0: "zero", 1: "single", 2: "multiple"})
    rows["history_kind"] = np.where(rows["property"].isin(person_relations), "person_role", "other")
    uncertain = [(r.get("primary_uncertain") if tier == "primary" else None) for r in records]
    rows["guess_wrong_period"] = [
        (k - len(set(g) | set(u if isinstance(u, list) else fallback or []))) / k if k else None
        for k, g, u, fallback in zip(rows.holder_count, rows.valid_applicable, uncertain, rows.uncertain)
    ]
    return rows, scores


def run(cfg, out):
    from src.models import load_model

    e = cfg.study
    materials = load_materials(e.inputs.materials, limit=e.limit)
    support = read_support(e.inputs.support)
    selection = e.inputs.get("wording_selection")
    archive = final_dated_answers(selection, cfg.model.name) if selection and e.get("wordings") else None
    if archive is not None and not archive["P1"]:
        raise ValueError(f"{selection}: no resolved year-last rows for {cfg.model.name}")
    jobs = annual_jobs(e, materials, support, load_templates(e.forms_config), final_answers=archive)
    model = load_model(cfg.model)
    rows, values = run_text(model, jobs, out, run_info(cfg), batch=e.batch, extra=EXTRA)
    if not e.forms and not e.inputs.planning:
        return
    support_values = support_scores(model, rows, support, e)
    emitted = {r["row"] for r in support_values if r["kind"] == "emitted"}
    dated = {r["row"] for r in rows if r["state_kind"] == "annual" and r["time"] is not None}
    table.write(out / "scores.jsonl", [r for r in values if r["row"] not in dated or r["row"] in emitted]
                + support_values, "scores")
    witnesses(rows, materials, support, e.recognition, e.tier)
    table.write(out / "rows.jsonl", rows, "rows", EXTRA)


def _crossover(points, handover) -> dict:
    """Zero crossings of a support difference over years."""
    valid = sorted((float(t), float(d)) for t, d in points if d is not None and isfinite(d))
    roots = set()
    for (a, x), (b, y) in zip(valid, valid[1:]):
        if x * y < 0:
            roots.add(a - x * (b - a) / (y - x))
    zero_years = [t for t, d in valid if d == 0]
    for t in zero_years:
        left = [d for y, d in valid if y < t and d != 0]
        right = [d for y, d in valid if y > t and d != 0]
        if left and right and left[-1] * right[0] < 0:
            roots.add(t)
    return {"points": [[t, d] for t, d in valid], "signed_years": [t - handover for t, _ in valid],
            "exact_zero_years": zero_years, "crossovers": sorted(roots), "displacements": [t - handover for t in sorted(roots)],
            "bracketed": bool(roots), "n_rows": len(points), "n_missing": len(points) - len(valid),
            "coverage": [valid[0][0], valid[-1][0]] if valid else None}


def _handover_window(intervals, t, outgoing, incoming):
    end_o = floor(t) if t != int(t) else t
    start_i = ceil(t) if t != int(t) else t
    o = [s for s in intervals.get(outgoing, []) if s.get("end") == end_o]
    i = [s for s in intervals.get(incoming, []) if s.get("start") == start_i]
    if not o or not i or o[0].get("start") is None or i[0].get("end") is None:
        return None
    return (o[0]["start"], i[0]["end"])


def handover_curves(cfg, out):
    """handover-curves.jsonl: per history, form and handover the displacement of the holder-support crossing."""
    e = cfg.study
    base = Path(e.inputs.rows) if e.inputs.rows else out / "rows.jsonl"
    rows = table.read(base, "rows")
    scores = table.read(base.with_name("scores.jsonl"), "scores")
    forms = {k: v["schedule"] for k, v in load_templates(e.forms_config)["forms"].items() if v["dated"]}
    holder = table.score_bank(scores, "holder")
    if not holder:
        return
    support = read_support(e.inputs.support)
    groups = defaultdict(list)
    for r in rows.itertuples():
        if r.row in holder and not r.excluded and r.form in forms:
            groups[r.history, forms[r.form]].append(r)
    by_form = {v: k for k, v in forms.items()}
    curves = []
    for (history, template), group in sorted(groups.items()):
        h = support[history]
        for t, o, i in h.handovers:
            window = _handover_window(h.intervals, t, o, i)
            points = [(r.time, bank[i] - bank[o] if bank.get(i) is not None and bank.get(o) is not None else None)
                      for r in group if window and window[0] <= r.time <= window[1] for bank in (holder[r.row],)]
            curve = _crossover(points, t)
            curves.append({"history_id": history, "subject_id": group[0].subject, "template_id": template,
                           "model": cfg.model.name, "form": by_form[template], "handover_year": t,
                           "outgoing": o, "incoming": i, "window": window, **curve,
                           "displacement": float(np.mean(curve["displacements"])) if curve["displacements"] else None})
    write_jsonl(out / "handover-curves.jsonl", curves)


def estimate(cfg, out):
    views = cfg.study.inputs.get("subject_views")
    transform = None
    if views:
        relations = load_templates(cfg.study.forms_config)["person_relations"]
        transform = lambda r, s: value_count_rows(r, s, views, relations, tier=cfg.study.applicability)
    extra = []
    if cfg.study.get("wordings"):
        from omegaconf import OmegaConf

        previous = transform
        def transform(rows, scores):
            if previous:
                rows, scores = previous(rows, scores)
            return wording_outcomes(rows, scores, cfg)
        extra = OmegaConf.to_container(cfg.study.wording_estimands, resolve=True)
    write_estimates(cfg, out, run_info(cfg), transform, extra_estimands=extra)


STAGES = {"run": run, "estimate": estimate, "curves": handover_curves}
