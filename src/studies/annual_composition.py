"""Greedy annual completions and the composition of wrong-period states."""
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path
from time import monotonic

import pandas as pd
from omegaconf import OmegaConf

from src.core import table
from src.core.known import applicability, completed_answer
from src.models import load_model
from src.reanalysis.conflict_share import conflict_states, semantic_conflicts
from src.study import plans
from src.study.runner import estimate_tables, run_info
from src.study.units import FinalReadout, Questions, replay_answers
from src.utils.formats import read_json, write_json, write_jsonl
from src.utils.hashing import seeded_order

EXTRA = {"property": str, "applicable": list, "prompt": str}


def sample_subjects(rows, fraction, seed):
    """Draw whole subjects within strata of observed relation sets."""
    if not 0 < fraction <= 1:
        raise ValueError("sample_fraction must be in (0, 1]")
    relations, strata = defaultdict(set), defaultdict(list)
    for r in rows:
        relations[r["subject_id"]].add(r["property_pid"])
    for s, pids in relations.items():
        strata[tuple(sorted(pids))].append(s)
    return {s for pids, ss in strata.items()
            for s in seeded_order(ss, seed, "subjects", pids)[:max(1, int(fraction * len(ss) + .5))]}


def roster(e):
    rows = plans.schedule(e.inputs.materials, e.template)
    if not rows or len({r["state_id"] for r in rows}) != len(rows):
        raise ValueError("annual composition requires a nonempty schedule with one prompt per state")
    subjects = sample_subjects(rows, e.sample_fraction, e.seed_key)
    return rows, [r for r in rows if r["subject_id"] in subjects]


def plan(cfg, out):
    population, chosen = roster(cfg.study)

    def counts(rows):
        groups = defaultdict(list, {"all": rows})
        for r in rows:
            groups[r["property_pid"]].append(r)
        return {p: dict(prompts=len(rs), histories=len({r["history_id"] for r in rs}),
                        subjects=len({r["subject_id"] for r in rs}),
                        set_valued=sum(len(r["applicability"]["applicable_ids"]) > 1 for r in rs))
                for p, rs in groups.items()}

    write_json(out / "roster.json", dict(population=counts(population), selected=counts(chosen),
               states=sorted(r["state_id"] for r in chosen)))
    return chosen


def generate(cfg, out, *, model=None, first_unit=None):
    e = cfg.study
    path = out / "rows.jsonl"
    if path.exists():
        raise FileExistsError(path)
    rows = plan(cfg, out)
    if model is None:
        settings = OmegaConf.to_container(cfg.model, resolve=True)
        settings["stop_token_ids"] = sorted(set(settings["stop_token_ids"]) | set(e.completion_stop_token_ids))
        model = load_model(settings)
    q = Questions(model, e.inputs.materials, template=e.template, sample_demonstrations=True,
                  share_demonstrations_by_history=True,
                  completion_seed=e.seed_key, dictionary=read_json(e.inputs.dictionary))
    read = partial(FinalReadout(e.inputs.support, e.inputs.name_caches), q, {}, line_only=True)
    ids = sorted(r["state_id"] for r in rows)
    ordered = sorted(ids, key=lambda s: len(q.ids(s)))
    batches = [ordered[i:i + e.unit_size] for i in range(0, len(ordered), e.unit_size)]
    batches.insert(0, batches.pop((len(batches) - 1) // 2))
    info = run_info(cfg)
    row_num = 0
    for i, batch in enumerate(batches):
        start = monotonic()
        answers = replay_answers(q, batch, read, max_new=e.max_new, batch=e.batch)
        records = []
        for sid, answer in answers.items():
            r = q.rows[sid]
            records.append(dict(info, **answer, row=row_num, unit=r["prompt_id"], state_id=sid,
                                subject=r["subject_id"], history=r["history_id"], time=r["year"],
                                form=e.template, property=r["property_pid"], arm="native", role="native",
                                applicable=r["applicability"]["applicable_ids"],
                                prompt=model.tokenizer.decode(q.ids(sid))))
            row_num += 1
        table.append_unit(path, out / "scores.jsonl", records, [], EXTRA)
        if i == 0 and first_unit is not None:
            first_unit(len(records), monotonic() - start)


def composition(rows, template, study):
    """Reuse the panel's same-form, requested-gold witness rule."""
    prompts = conflict_states(rows, [template], study, include_unannotated=True)
    states = semantic_conflicts(prompts).rename(columns={"known": "produced_elsewhere"})
    keys = ["model", "subject", "history", "time"]
    rows = rows.merge(states[keys + ["produced_elsewhere"]], on=keys, how="left", validate="one_to_one")
    rows["wrong_period"] = rows.produced_elsewhere.notna()
    rows["produced_elsewhere"] = rows.produced_elsewhere.eq(True)
    rows["completed"] = [completed_answer(r) for r in rows.to_dict("records")]
    gold = [applicability(r) for r in rows.to_dict("records")]
    rows["gold_size"] = list(map(len, gold))
    rows["unclassified"] = rows.wrong_period & rows.gold_size.eq(0)
    rows["never_produced"] = rows.wrong_period & ~rows.unclassified & ~rows.produced_elsewhere
    exposure, missing = Counter(), defaultdict(set)
    for r, gs in zip(rows.itertuples(), gold, strict=True):
        exposure.update((r.model, r.history, g) for g in gs)
        if not r.completed:
            missing[r.model, r.history].update(gs)
    rows["np_no_other_valid_year"] = [r.never_produced and all(exposure[r.model, r.history, g] == 1 for g in gs)
                                     for r, gs in zip(rows.itertuples(), gold, strict=True)]
    rows["np_incomplete_witness"] = [r.never_produced and bool(missing[r.model, r.history].intersection(gs))
                                     for r, gs in zip(rows.itertuples(), gold, strict=True)]
    return rows


def estimate_stage(cfg, out):
    e = cfg.study
    path = Path(e.inputs.rows) if e.inputs.rows else out / "rows.jsonl"
    rows = table.read(path, "rows", EXTRA)
    _, chosen = roster(e)
    if set(rows.state_id) != {r["state_id"] for r in chosen} or set(rows.model) != {cfg.model.name}:
        raise ValueError("composition requires the complete single-model roster")
    info = run_info(cfg)
    rows = composition(rows, e.template, rows.study.unique().item())
    fields = ["wrong_period", "produced_elsewhere", "never_produced", "unclassified",
              "np_no_other_valid_year", "np_incomplete_witness"]
    write_jsonl(out / "state-composition.jsonl", rows[["state_id", "subject", "property", "completed", "gold_size",
                                                     *fields]].to_dict("records"))
    rows = pd.concat([rows, rows.assign(property="all")], ignore_index=True)
    masks = {"all_prompts": pd.Series(True, index=rows.index), "completed_prompts": rows.completed,
             "all_wpa": rows.wrong_period, "decidable_wpa": rows.wrong_period & ~rows.unclassified,
             "single_valued_wpa": rows.wrong_period & rows.gold_size.eq(1)}
    specs, counts = [], []
    for cohort, mask in masks.items():
        metrics = fields[1:] if cohort.endswith("_wpa") else ["wrong_period", "completed"]
        for prop, group in rows.groupby("property"):
            part = group.loc[mask]
            counts.append(dict(property=prop, cohort=cohort, states=len(part), subjects=part.subject.nunique(),
                               **{metric: int(part[metric].sum()) for metric in metrics}))
        for metric in metrics:
            name = f"{cohort}/{metric}"
            rows[name] = rows[metric].astype(float).where(mask)
            spec = dict(value=f"column:{name}", arm={}, by=["property"], unit="subject")
            specs += [dict(spec, name=f"{name}/state", statistic="ratio", params={"per_unit": "rows"}),
                      dict(spec, name=f"{name}/subject", statistic="mean")]
    write_json(out / "counts.json", counts)
    estimate_tables(rows, pd.DataFrame(), specs, out, B=e.B, seed=e.seed, run=info)


STAGES = {"plan": plan, "run": generate, "estimate": estimate_stage}
