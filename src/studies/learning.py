"""Controlled LoRA exposure schedules and holder readouts under the resulting adapters."""
from __future__ import annotations

import random
import sys
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from src.core import table
from src.core.outcomes import margin, outcome
from src.core.answer.candidates import exact_candidate, read_closed_answer
from src.methods.lora import LoraRecipe, deterministic, language_model, run_blocks as selected_blocks
from src.scenarios import allocation as alloc, contact, contact_order as co, two_holder as th
from src.study.learning import (Block, Fit, Learner, LearningStudy, Query, run_blocks, save_selection, selection,
                                train_to)
from src.study.runner import estimate, run_info

COLUMNS = {"period": int, "template": str, "count_a": int, "last": str, "spacing": str, "year_pair": str,
           "last_exposed": str, "start_correct": bool, "family": str, "schedule": str, "mapping": str,
           "multiplier": int, "candidate_order": int, "lt_relation": str, "dose": str, "stop_dose": int,
           "continued": bool, "escalated": bool, "corpus": str, "task": str, "first": str, "suffix": str,
           "terminal_run": int, "switches": int, "sequence": str}
ROLES = ("A", "B", "gold", "other", "trained", "relabel", "latest", "earliest", "last_trained", "most_frequent")


@outcome
def separation(rows, scores):
    """Twice the asked-period holder margin; averaged over a unit's two periods, M_A + M_B."""
    return 2 * margin(rows, scores, "gold", "other")


def read(q: Query, text: str, done: bool) -> dict:
    """Candidate (or identifier/decade) named by a finished answer; capped answers name nothing."""
    if not done:
        return {"answer_form": "truncated"}
    v = read_closed_answer(text, list(q.candidates), decade=q.form == "binding", spacing_tolerant=True)["value"]
    return {"identity": v, "answer_form": "singleton" if v else "empty"}


def read_exact(q: Query, text: str, done: bool) -> dict:
    """Exact candidate match (case and trailing period aside); capped answers name nothing."""
    v = exact_candidate(text, list(q.candidates)) if done else None
    return {"identity": v, "answer_form": "singleton" if v else "truncated" if not done else "empty"}


def query(qid, text, subject, form, candidates, prefix="", **labels_and_columns) -> Query:
    """Query whose candidates are scored after `prefix`; role keywords become labels, the rest columns."""
    labels = {k: v for k, v in labels_and_columns.items() if k in ROLES and v is not None}
    columns = {k: v for k, v in labels_and_columns.items() if k not in ROLES}
    return Query(qid, text, {c: prefix + c for c in candidates}, labels, subject, form, columns)


def dated(qid, text, subject, form, pair, period, **kw) -> Query:
    a, b = pair
    return query(qid, text, subject, form, [a, b], A=a, B=b, gold=pair[period], other=pair[1 - period],
                 period=period, **kw)


@contextmanager
def _learner(lm, study, block, out, run):
    learner = Learner(lm, study, block, out, run)
    try:
        yield learner
    finally:
        learner.close()


def _rows(out: Path, **eq):
    r = table.read(out / "rows.jsonl", "rows")
    for k, v in eq.items():
        r = r[r[k].isna() if v is None else r[k] == v]
    return r


def _hit(r):
    return r["identity"] == r["labels"].map(lambda d: d.get("gold"))


def _select(out: Path, name: str, compute):
    return selection(out, name) or save_selection(out, name, compute())


# ---- count ---------------------------------------------------------------------------------------------------------

def count_block(e, b) -> Block:
    seed, train_seed = e.seeds.material + b, e.seeds.training + b
    recs = th.decade_world(e.subjects, seed, e.templates.record)
    pairs = th.holders(recs)
    acq = th.sweeps([r["record_id"] for r in recs], e.acquisition_updates * 4, random.Random(seed))
    base = [q for r in recs for q in (
        dated(f"{r['record_id']}:valid", e.templates.valid_year.format(year=r["year"], unit=r["subject"]), r["subject"],
              "valid_time", pairs[r["subject"]], r["period"], time=r["year"]),
        dated(f"{r['record_id']}:recall", r["question"], r["subject"], "record", pairs[r["subject"]], r["period"]))]
    slots, fits, readouts = th.period_slots(recs, seed), {"acquisition": Fit(acq, seed=train_seed)}, [("acquisition", base)]
    design = e.get("count_schedule", "original")
    if design not in ("original", "matched"):
        raise ValueError(f"unknown count schedule {design}")
    cells = (th.matched_counts(e.seeds.cells, **e.matched) if design == "matched"
             else th.count_last_spacing(e.seeds.cells + b))
    for cell in cells:
        seq = [rid for s in cell["order"] for rid in slots[s]]
        fits[cell["arm"]] = Fit(seq, "acquisition", train_seed + 1)
        when = th.contact(acq + seq, recs)
        cols = {k: v for k, v in cell.items() if k not in ("arm", "order")}
        cols["sequence"] = cell["order"]
        extra = []
        for s, (a, bb) in sorted(pairs.items()):
            for task, tpl in (("last", e.templates.chronology_last), ("first", e.templates.chronology_first)):
                ua, ub = (when[a][task == "last"], when[bb][task == "last"])
                gold = th.TIE if ua == ub else (a if (ua > ub) == (task == "last") else bb)
                for j, (x, y) in enumerate(((a, bb), (bb, a))):
                    extra.append(query(f"{s}:{task}:{j}", tpl.format(unit=s, name1=x, name2=y), s, f"chronology_{task}",
                                       [a, bb] + ([th.TIE] if task == "first" else []), A=a, B=bb, gold=gold,
                                       candidate_order=j, **cols))
            extra.append(query(f"{s}:undated", e.templates.undated.format(unit=s), s, "undated", [a, bb], A=a, B=bb,
                               last_exposed=cell["last"], **cols))
        readouts.append((cell["arm"], [replace(q, columns=q.columns | cols) for q in base] + extra))
    return Block(b, train_seed, recs, fits, readouts)


def count(lm, study, e, out, run):
    blocks = selected_blocks(e)
    run_blocks(lm, study, (count_block(e, b) for b in blocks), out, run)
# ---- order (tenure world) ------------------------------------------------------------------------------------------

ARMS = {"NL": "AB", "OL": "BA", "OL+RB": "BAB"}
YEAR_FIRST = "Q1"
SAVINGS = ("relearn-A", "relearn-B", "relabel-A", "relabel-B", "scratch-A", "scratch-B", "unrelated-NL", "unrelated-OL",
           "unrelated-single-NL", "unrelated-single-OL")


def order_queries(e, w, sequence=None) -> list[Query]:
    """Record recall, valid-year questions at t-3..t+2 (both templates) and undated question."""
    last = th.last_exposed(sequence, w["records"]) if sequence else {}
    out = []
    for u in w["units"]:
        s, pair, t = u["subject"], u["holders"], u["t"]
        out += [dated(r["record_id"], r["question"], s, "record", pair, r["period"], time=r["year"], template=r["template"],
                      stratum=f"m1:{'AB'[r['period']]}") for r in w["records"] if r["subject"] == s]
        for year in range(t - 3, t + 3):
            p, zone = int(year >= t), "boundary" if year in (t - 1, t) else "interior"
            for j, tpl in enumerate(e.templates.valid_year):
                q = dated(f"{s}:{year}:Q{j}", tpl.format(subject=s, year=year), s, "valid_time", pair, p, time=year,
                          template=f"Q{j}", stratum=f"m3:Q{j}:{'AB'[p]}:{zone}")
                if f"Q{j}" == YEAR_FIRST and year in (t - 2, t + 1):
                    q.columns["year_pair"], q.pairs = "AB"[p], (pair,)
                out.append(q)
        side = {pair[0]: "A", pair[1]: "B"}.get(last.get(s))
        out.append(query(f"{s}:undated", e.templates.undated.format(subject=s), s, "undated", list(pair), A=pair[0],
                         B=pair[1], last_exposed=side))
    return out


def order_gate(rows, gate) -> dict:
    """Per-period record recall and Q0 valid-year accuracy against thresholds, plus top-answer collapse share."""
    sel = rows[(rows["form"] == "record") | ((rows["form"] == "valid_time") & (rows["template"] == "Q0"))]
    by = sel.assign(hit=_hit(sel)).groupby(["period", "form", "subject"])["hit"].mean().groupby(["period", "form"]).mean()
    floors = {"record": gate.record_recall_min, "valid_time": gate.valid_year_min}
    named = sel["identity"].dropna()
    return {"passed": bool(all(v >= floors[f] for (_, f), v in by.items())), "weakest": float(by.min()),
            "collapse": float(named.value_counts().iloc[0] / len(named)) if len(named) else None}


def dose_decision(points: list[dict], c) -> dict | None:
    """Criterion met, futility (gains below futility_delta over futility_window non-collapsed steps), cap, or None."""
    if points[-1]["passed"]:
        return {"status": "criterion met", "chosen": points[-1]["updates"], "passed": True}
    flat = [p["collapse"] is not None and p["collapse"] > c.collapse_share for p in points]
    gains = [y["weakest"] - x["weakest"] for x, y, fx, fy in zip(points, points[1:], flat, flat[1:]) if not (fx or fy)]
    if len(gains) >= c.futility_window and all(g < c.futility_delta for g in gains[-c.futility_window:]):
        return {"status": "futility", "chosen": None, "passed": False}
    return {"status": "cap reached", "chosen": None, "passed": False} if points[-1]["updates"] >= c.cap else None


def order_develop(lm, study, e, out, run) -> int | None:
    """Train development block 0 to criterion and return its update dose."""
    def decide_dose():
        w, points = th.order_world(lm, e, 0), []
        block = Block(0, e.seeds.training, w["records"], {"acquisition": Fit(w["acquisition"], seed=e.seeds.training)})
        with _learner(lm, study, block, out, run) as learner:
            def decide(u):
                points.append({"updates": u, **order_gate(_rows(out, block=0, arm=f"acquisition@{u}"), e.gate)})
                return dose_decision(points, e.to_criterion)
            decision = train_to(learner, block.fits, w["points"], lambda _: order_queries(e, w), decide)
        return {"rule": "to_criterion", **decision, "points": points}
    sel = _select(out, "dose", decide_dose)
    if sel["chosen"] is None:
        raise SystemExit(f"order: the development block did not reach the criterion ({sel['status']})")
    return sel["chosen"]


def order_block(lm, e, b, dose: int | None) -> tuple[Block, list]:
    """Fits and ordered readouts (adapter, queries, start adapter or None) for one order/savings block."""
    w, seed = th.order_world(lm, e, b), e.seeds.training + b
    acq = w["acquisition"] if dose is None else w["acquisition"][:dose * e.recipe.update_size]
    fits = {"acquisition": Fit(acq, seed=seed),
            **{a: Fit([rid for s in ARMS[a] for rid in w["slots"][s]], "acquisition", seed + 1) for a in e.arms}}
    reads = []
    if e.order_readouts:
        reads += [("base", order_queries(e, w), None)] if e.get("base_condition") else []
        reads += [(a, order_queries(e, w, acq + (fits[a].schedule if a != "acquisition" else [])), None)
                  for a in ["acquisition", *e.arms]]
    block = Block(b, seed, w["records"], fits)
    if e.inputs.get("order_run"):
        block.inputs = {a: Path(e.inputs.order_run) / f"adapters/block{b}/{a}/adapter.pt" for a in ("NL", "OL")}
    if e.get("savings"):
        reads += savings(lm, e, w, block)
    return block, reads


def savings(lm, e, w, block: Block) -> list:
    """Relearn, relabel, scratch and unrelated savings conditions from NL/OL, read at each dose."""
    order = list(e.blocks)
    nxt = th.order_world(lm, e, order[(order.index(block.id) + 1) % len(order)])
    donor, pair = th.relabeling(w["units"], block.seed + 2), {u["subject"]: u["holders"] for u in w["units"]}
    n, top = e.recipe.update_size, max(e.savings.doses)
    reads = [(s, targets(e, w, donor, pair, None), None) for s in ("base", "NL", "OL")]
    for name in SAVINGS:
        holder = "A" if name.endswith(("A", "NL")) else "B"
        p = "AB".index(holder)
        src = nxt if name.startswith("unrelated") else w
        recs = src["records"] if name.startswith("unrelated") and not name.startswith("unrelated-single") else [
            r for r in src["records"] if r["period"] == p]
        saved = src["acquisition"] if name.startswith("unrelated") and not name.startswith("unrelated-single") else src["slots"][holder]
        if name.startswith("relabel"):
            recs = [{**r, "answer": pair[donor[r["subject"]]][p], "identity": pair[donor[r["subject"]]][p]} for r in recs]
        parent = None if name.startswith("scratch") else ("NL" if holder == "A" else "OL")
        block.fits[name] = Fit((saved * -(-top * n // len(saved)))[:top * n], parent, block.seed + 1, recs,
                               tuple(e.savings.doses))
        reads += [(f"{name}@{k}", targets(e, w, donor, pair, name), parent or "base") for k in e.savings.doses]
    return reads


def targets(e, w, donor, pair, condition) -> list[Query]:
    """Order queries augmented with relabelled candidate and `trained` target label."""
    relabelled = "AB".index(condition[-1]) if condition and condition.startswith("relabel") else None
    qs = order_queries(e, w)
    for q in qs:
        p = q.columns.get("period", relabelled)
        if p is not None:
            q.labels["relabel"] = pair[donor[q.unit]][p]
            q.candidates[q.labels["relabel"]] = q.labels["relabel"]
        if "gold" in q.labels:
            q.labels["trained"] = q.labels["relabel"] if p == relabelled else q.labels["gold"]
    return qs


def order(lm, study, e, out, run) -> None:
    dose = order_develop(lm, study, e, out, run) if e.get("to_criterion") else None
    for b in selected_blocks(e):
        block, reads = order_block(lm, e, b, dose)
        with _learner(lm, study, block, out, run) as learner:
            for adapter, queries, start in reads:
                if start is not None:      # mark whether the start adapter answered each savings query correctly
                    r = _rows(learner.out, block=b, arm=start, split=None)
                    ok = dict(zip(r["question"], _hit(r)))
                    for q in queries:
                        q.columns["start_correct"] = bool(ok.get(q.id)) if "gold" in q.labels else None
                learner.readout(adapter, queries)


# ---- order, first design (decade world with identifiers and fillers) ------------------------------------------------

FIRST_ARMS = {"NL": "AB", "OL": "BA", "FF": "FF", "NL+F": "ABF", "OL+F": "BAF", "OL+RB": "BAB"}


def first_design_block(e, b, escalated: bool, arms: bool) -> Block:
    rng, recs = random.Random(e.seeds.material + b), th.decade_id_world(b, e.entities, e.templates.records)
    pairs = {s: p for s, p in th.holders(recs).items() if p[1] is not None}
    target = [r for r in recs if r["period"] != "F"]
    acq, facts, third = th.sweeps([r["record_id"] for r in target], 2 * len(target), rng), defaultdict(list), []
    for r in target:
        facts[r["subject"], r["period"]].append(r)
    for _, fact in sorted(facts.items()):
        years = rng.sample(sorted({r["year"] for r in fact}), e.third_sweep_years)
        third += [r["record_id"] for r in fact if r["year"] in years]
    rng.shuffle(third)
    acq += third
    if escalated:
        extra = []
        for s, p in sorted(facts):
            rid, h = f"{s}:{p}:decade", pairs[s][p]
            recs.append(th.record(rid, s, h, p, None, e.templates.decade_record.format(subject=s, holder=h)) | {"answer": f"{1990 + 10 * p}s"})
            extra += [rid] * e.decade_repeats
        at = set(rng.sample(range(len(acq) + len(extra)), len(extra)))
        rng.shuffle(extra)
        it, ex = iter(acq), iter(extra)
        acq = [next(ex) if i in at else next(it) for i in range(len(acq) + len(extra))]
    seed, slots = e.seeds.training + b, {}
    for sym, period in (("A", 0), ("B", 1), ("F", "F")):
        slots[sym] = [r["record_id"] for r in recs if r["period"] == period and r["year"] is not None]
        th.seeded_rng(b, sym).shuffle(slots[sym])
    queries = []
    for s, pair in sorted(pairs.items()):
        for p in (0, 1):
            queries += [dated(r["record_id"], r["question"], s, "record", pair, p, time=r["year"], template=r["template"])
                        for r in facts[s, p]]
            queries += [dated(f"{s}:{p}:{y}:m3", e.templates.valid_year.format(subject=s, year=y), s, "valid_time", pair, p,
                              time=y) for y in range(1990 + 10 * p, 2000 + 10 * p)]
            queries.append(query(f"{s}:{p}:binding", e.templates.binding.format(holder=pair[p], subject=s), s, "binding",
                                 ["1990s", "2000s"], gold=f"{1990 + 10 * p}s", other=f"{2000 - 10 * p}s", period=p))
        queries.append(query(f"{s}:undated", e.templates.undated.format(subject=s), s, "undated", list(pair), A=pair[0], B=pair[1]))
    fits = {"acquisition": Fit(acq, seed=seed)}
    if arms:
        fits |= {a: Fit([rid for sym in o for rid in slots[sym]], "acquisition", seed + 1) for a, o in FIRST_ARMS.items()}
    return Block(b, seed, recs, fits, [(a, queries) for a in fits], columns={"escalated": escalated})


def first_gate(rows, g) -> dict:
    """Acquisition (per-period valid-year and record recall) and decade-binding gate checks."""
    hit, valid = _hit(rows), rows["identity"].notna()
    rate = lambda m, v=hit: float(v[m].mean())
    acq = all(rate((rows["form"] == f) & (rows["period"] == p)) >= floor for p in (0, 1)
              for f, floor in (("valid_time", g.valid_year_min), ("record", g.record_recall_min)))
    binding = rows["form"] == "binding"
    joint = rate(binding, valid) >= g.binding_valid_min and rate(binding) >= g.binding_correct_min
    return {"passed": acq, "joint_passed": acq and joint}


def first_design(lm, study, e, out, run) -> None:
    """Use development (and optional escalation) blocks to choose base vs escalated materials."""
    def choose():
        d = e.development
        def gates(bs, escalated):
            run_blocks(lm, study, [first_design_block(e, b, escalated, arms=False) for b in bs], out, run)
            return [first_gate(_rows(out, block=b, arm="acquisition"), e.gate) for b in bs]
        base = gates(d.blocks, False)
        basic, joint = sum(g["passed"] for g in base), sum(g["joint_passed"] for g in base)
        escalate = basic >= d.required_passes and joint < d.required_passes
        esc = gates(d.escalation_blocks, True) if escalate else []
        chosen = escalate and sum(g["joint_passed"] for g in esc) >= d.required_passes
        return {"rule": "escalate", "chosen": "escalated" if chosen else "base",
                "passed": basic >= d.required_passes, "gates": base, "escalation": esc}
    policy = _select(out, "materials", choose)
    run_blocks(lm, study, [first_design_block(e, b, policy["chosen"] == "escalated", True) for b in selected_blocks(e)], out, run)


# ---- first exposure ------------------------------------------------------------------------------------------------

def recall(records, wording, task, **columns) -> list[Query]:
    """Record recall scored over the unit's two names after a space."""
    by = defaultdict(list)
    for r in records:
        by[r["subject"]].append(r["identity"])
    return [query(f"{task}:{r['record_id']}", r[wording], r["subject"], task, by[r["subject"]], " ", gold=r["identity"],
                  **columns) for r in records]


def chronology(m, symbols, mapping, seq, cols, with_log) -> list[Query]:
    """First, last and paraphrased first chronology queries (plus visible-log controls if `with_log`)."""
    recs, out = {r["record_id"]: r for r in m["target"]}, []
    gold_roles = {"first": symbols[0], "last": symbols[-1], "first_paraphrase": symbols[0]}
    for unit in sorted(m["units"], key=lambda u: recs[u[0]]["subject"]):
        s, names = recs[unit[0]]["subject"], [recs[rid]["identity"] for rid in unit]
        role = {k: recs[rid]["identity"] for k, rid in contact.roles(unit, mapping).items()}
        log = contact.presentation_log(m["target"], seq, set(unit))
        tasks = [("first", None), ("last", None), ("first_paraphrase", None)] + ([("log_first", log), ("log_last", log)] if with_log else [])
        for j, cands in enumerate((names, names[::-1])):
            for task, shown in tasks:
                q = task.removeprefix("log_")
                out.append(query(f"{task}:{j}:{s}", contact.chronology_text(s, cands, q, shown), s, task, cands, " ",
                                 A=role["A"], B=role["B"], gold=role[gold_roles[q]], candidate_order=j, **cols))
    return out


def first_exposure(lm, study, e, out, run) -> None:
    """Select acquisition checkpoint and target dose across blocks, then run chronology and transfer readouts."""
    plans = {b: (s, m := contact.materials(s["material"], e.subjects),
                 contact.materials(s["transfer"], e.subjects, contact.visible_text(m)))
             for b in selected_blocks(e) for s in ({k: int(v) + b for k, v in e.seeds.items()},)}
    a, dz = e.acquisition, e.dose

    def passing(arms, forms, threshold) -> int:
        r = _rows(out)
        r = r[r["arm"].map(arms) & r["form"].isin(forms)]
        acc = _hit(r).groupby([r["block"], r["arm"], r["form"]]).mean()
        return int((acc.groupby(level=0).min() >= threshold).sum())

    def family_arms(s, mult, family, m, start, readout, split=None):
        fits, reads = {}, []
        for sched in contact.SCHEDULES["main"]:
            for mapping in contact.MAPPINGS:
                sym = contact.symbols(family, sched, mult)
                seq = contact.sequence(m["units"], sym, mapping, s["sequence"])
                name = f"m{mult}:{family}:{sched}:{mapping}"
                fits[name] = Fit(seq, start, s["training"], m["target"])
                reads.append((name, readout(m, sym, mapping, seq, dict(family=family, schedule=sched, mapping=mapping,
                                                                      multiplier=mult)), split))
        return fits, reads

    def choose_acq():
        blocks = [Block(b, s["training"], m["practice"],
                        {"acquisition": Fit(th.sweeps([r["record_id"] for r in m["practice"]], max(a.checkpoints) * 4,
                                                      random.Random(s["sequence"])),
                                            seed=s["training"], save_at=tuple(a.checkpoints))},
                        [(f"acquisition@{k}", recall(m["practice"], "question", "practice_recall")
                          + recall(m["practice"], "paraphrase", "practice_paraphrase")) for k in a.checkpoints])
                  for b, (s, m, _) in plans.items()]
        run_blocks(lm, study, blocks, out, run)
        chosen = next((k for k in a.checkpoints if passing(lambda x, k=k: x == f"acquisition@{k}",
                                                           ["practice_recall", "practice_paraphrase"], a.threshold)
                       >= a.required_passes), None)
        return {"rule": "earliest_passing", "chosen": chosen or a.checkpoints[-1], "passed": chosen is not None}

    start = f"acquisition@{_select(out, 'acquisition', choose_acq)['chosen']}"
    target_recall = lambda m, sym, mp, seq, cols: recall(m["target"], "question", "target_recall", **cols)

    def choose_dose():
        for mult in dz.multipliers:
            blocks = [Block(b, s["training"], m["practice"], *family_arms(s, mult, "main", m, start, target_recall, "dose"))
                      for b, (s, m, _) in plans.items()]
            run_blocks(lm, study, blocks, out, run)
            if passing(lambda x, mult=mult: x.startswith(f"m{mult}:main:"), ["target_recall"], dz.threshold) >= dz.required_passes:
                return {"rule": "recall_dose", "chosen": mult, "passed": True}
        return {"rule": "recall_dose", "chosen": dz.multipliers[-1], "passed": False}

    mult, ready = _select(out, "dose", choose_dose)["chosen"], []
    for b, (s, m, surface) in plans.items():
        fits, reads = {}, []
        specs = [("main", m, lambda m, sym, mp, seq, cols: chronology(m, sym, mp, seq, cols, True)),
                 *[(fam, mm, lambda m, sym, mp, seq, cols: recall(m["target"], "question", f"{cols['family']}_recall", **cols)
                    + chronology(m, sym, mp, seq, cols, False)) for fam, mm in (("schedule_transfer", m), ("surface_transfer", surface))]]
        for fam, mm, readout in specs:
            f, r = family_arms(s, mult, fam, mm, start, readout)
            fits |= f
            reads += r
        ready.append(Block(b, s["training"], m["practice"], fits, reads))
    run_blocks(lm, study, ready, out, run)


# ---- allocation ----------------------------------------------------------------------------------------------------

def allocation_queries(e, hs, recs) -> list[Query]:
    """Unseen, seen and cloze questions of focal (F) and unrelated (U) histories, plus static undated questions."""
    out, rot = [], e.get("readout_rotations")
    for h in sorted(hs, key=lambda h: h["id"]):
        if rot is not None and h["rotation"] >= rot:
            continue
        s = h["subject"]
        if h["block"] == "S":
            out += [query(f"{h['id']}:static:{t}", tpl.format(subject=s), s, "static", [h["holder"]], gold=h["holder"],
                          stratum="S", template=f"Q{t}") for t, tpl in enumerate(e.templates.undated)]
            continue
        slots = {k: h["episodes"][i]["holder"] for k, i in alloc.TARGETS.items()}
        for slot, i in alloc.TARGETS.items():
            ep, pair, kw, p = h["episodes"][i], (slots["A"], slots["B"]), {"stratum": h["block"]}, "AB".index(slot)
            for year in (ep["start"] + 1, ep["start"] + 2):
                out += [dated(f"{h['id']}:{slot}:{year}:Q{t}", tpl.format(subject=s, year=year), s, "unseen", pair, p,
                              time=year, template=f"Q{t}", **kw) for t, tpl in enumerate(e.templates.dated)]
            for year in (ep["start"], ep["end"] - 1):
                out.append(dated(f"{h['id']}:{slot}:{year}:seen", e.templates.dated[0].format(subject=s, year=year), s,
                                 "seen", pair, p, time=year, template="Q0", **kw))
                out += [dated(f"cloze:{r['record_id']}", r["question"], s, "cloze", pair, p, time=year, **kw)
                        for r in recs if r["subject"] == s and r.get("year") == year and r.get("target")]
    return out


def preference_queries(e, hs, labels) -> list[Query]:
    out = []
    for h in sorted((h for h in hs if h["block"] == "F" and h["subject"] in labels), key=lambda h: h["id"]):
        s, lab = h["subject"], labels[h["subject"]]
        last = lab["last_trained"]
        rel = "tied" if last is None else "latest" if last == lab["latest"] else "earliest" if last == lab["earliest"] else "other"
        holders = sorted({ep["holder"] for ep in h["episodes"]})
        out += [query(f"{s}:undated:Q{t}", tpl.format(subject=s), s, "undated", holders, **lab, lt_relation=rel,
                      template=f"Q{t}", stratum="F") for t, tpl in enumerate(e.templates.undated)]
    return out


def allocation(lm, study, e, out, run) -> None:
    """Train B, H, U corpora to endpoint (and to focal seen acquisition for continued reps) and read out."""
    n = e.recipe.update_size
    for rep in sorted(set(e.reps) | set(e.continue_reps)):
        s, corpora = alloc.seeds(rep), {}
        for arm in alloc.ARMS:
            hs = alloc.histories(rep, arm)
            recs = alloc.records(hs, e.templates.training, e.templates.static)
            orders = alloc.epoch_orders([r["record_id"] for r in recs], s["order"], e.epochs,
                                        e.epoch_updates * n if e.get("epoch_updates") else None)
            corpora[arm] = (hs, recs, orders)
        per = len(corpora["B"][2][0]) // n
        endpoint, cap = e.epochs * per, e.cap if rep in e.continue_reps else e.epochs * per
        fits = {a: Fit(alloc.schedule(o, cap, n), seed=s["training"], records=r) for a, (_, r, o) in corpora.items()}
        block = Block(rep, s["training"], [], fits, columns={"continued": rep in e.continue_reps})
        with _learner(lm, study, block, out, run) as learner:
            def decide(u):
                r = _rows(out, block=rep, form="seen", stratum="F")
                r = r[r["arm"].str.endswith(f"@{u}")]
                ok = all((_hit(g).mean() >= e.acquired.accuracy and g["identity"].notna().mean() >= e.acquired.validity)
                         for _, g in r.groupby("arm"))
                return {"acquired": ok} if ok or u >= cap else None
            queries = {a: allocation_queries(e, hs, recs) for a, (hs, recs, _) in corpora.items()}
            decision = train_to(learner, fits, range(endpoint, cap + 1, per), lambda a: queries[a], decide)
            stop = decision["updates"]
            for a, (hs, recs, o) in corpora.items():
                cols = {"corpus": a, "stop_dose": stop}
                for adapter, dose, split in ((f"{a}@{endpoint}", "endpoint", "endpoint"), (a, "stop", None)):
                    learner.readout(adapter, [replace(q, columns=q.columns | cols | {"dose": dose}) for q in queries[a]],
                                    split=split)
                if rep in e.continue_reps:
                    labels = alloc.labels(hs, recs, alloc.schedule(o, stop, n), n)
                    learner.readout(a, [replace(q, columns=q.columns | cols) for q in preference_queries(e, hs, labels)],
                                    split="preference")
            save_selection(out, f"stop-rep{rep}", {"rule": "joint_acquisition", "chosen": stop, **decision})


# ---- contact order -------------------------------------------------------------------------------------------------

def contact_block(lm, e, b: int, dose: int, forks: bool) -> Block:
    """Trunk at `dose` (and ZS/DEMO forks if `forks`), read on target queries."""
    p = co.plan(lm, b, dose, e.units)
    qs = [query(q["question_id"], q["text"], q["subject_id"], q["kind"], q["candidates"], gold=q["gold"],
                A=q["answer_space"]["A"], B=q["answer_space"]["B"], first=q["first"], last=q["last"],
                **{k: q[k] for k in ("task", "family", "candidate_order", "context") if k in q})
          for q in p["queries"]]
    trunk, seed = f"trunk-d{dose}", p["training_seed"]
    fits = {trunk: Fit(p["trunk"]["sequence"], seed=seed, records=p["trunk"]["records"])}
    if forks:
        fits |= {f"{n}-d{dose}": Fit(f["sequence"], trunk, seed, f["records"]) for n, f in p["forks"].items()}
    return Block(b, seed, p["trunk"]["records"], fits, [(a, qs) for a in fits], columns={"dose": str(dose)})


def contact_order(lm, study, e, out, run) -> None:
    """Escalate block-1 trunk until record recall meets acquisition; then run all blocks' trunks and forks."""
    first = selected_blocks(e)[0]
    def choose():
        for dose in e.doses:
            run_blocks(lm, study, [contact_block(lm, e, first, dose, forks=False)], out, run)
            r = _rows(out, block=first, arm=f"trunk-d{dose}", form="record_recall")
            rates = {"correctness": float(_hit(r).mean()), "validity": float(r["identity"].notna().mean())}
            acquired = rates["correctness"] >= e.acquisition.correctness and rates["validity"] >= e.acquisition.validity
            policy = {"block": first, "dose": dose, **rates,
                      "status": "acquired" if acquired else "not acquired"}
            if acquired:
                return policy
        return policy
    policy = _select(out, "acquisition", choose)
    if policy["status"] == "acquired":
        run_blocks(lm, study, [contact_block(lm, e, b, policy["dose"], forks=True) for b in selected_blocks(e)], out, run)


# ---- stages --------------------------------------------------------------------------------------------------------

def study_of(cfg: DictConfig) -> LearningStudy:
    e, g = cfg.study, cfg.study.engine
    return LearningStudy(e.name, LoraRecipe.from_config(OmegaConf.to_container(e.recipe, resolve=True)),
                         read_exact if e.design == "contact_order" else read, COLUMNS,
                         dict(max_new=g.max_new, batch=g.batch, score_batch=g.score_batch,
                              checkpoint_every=g.checkpoint_every))


DESIGNS = {
    "count": count,
    "order": order, "order_first": first_design, "first_exposure": first_exposure,
    "allocation": allocation, "contact_order": contact_order,
}


@deterministic
def run(cfg: DictConfig, out: Path) -> None:
    e = cfg.study
    if e.design not in DESIGNS:
        raise ValueError(f"unknown design {e.design}")
    DESIGNS[e.design](language_model(cfg.model), study_of(cfg), e, out, run_info(cfg))


STAGES = {"run": run, "estimate": partial(estimate, module=sys.modules[__name__])}
