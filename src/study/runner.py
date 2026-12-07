"""The intervention study (units, their arms, one readout; rows appended per unit, resumed by RESUME) and the generic
estimate stage. Pass 1 runs the native row, treatments and unmeasured controls; pass 2 the measured controls."""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd
from omegaconf import OmegaConf

from src.core import table
from src.core.stats import estimate as estimate_rows
from src.interventions import Row, run as engine_run
from src.methods import controls as low
from src.methods.controls import MEASURED, joint
from src.study.arms import NATIVE, Arm
from src.utils.formats import read_json, read_jsonl, write_jsonl

ATTEMPTS = 6
RESUME = ("unit", "form", "adapter", "block", "shard")   # a unit is run once per form and adapter


@dataclass
class Unit:
    id: str
    subject: str
    prompt: list[int]
    candidates: dict[str, list[int]] = field(default_factory=dict)   # identity -> its token ids (scored)
    labels: dict = field(default_factory=dict)                       # role -> identity
    columns: dict = field(default_factory=dict)                      # history, fold, stratum, time, form, ...
    data: dict = field(default_factory=dict)                         # what the study's arms read


@dataclass(frozen=True)
class Study:
    name: str
    units: Callable[[], list[Unit]]
    arms: Callable[[Unit], list[Arm]]
    read: Callable[[Unit, list[int], bool], dict]     # -> text, identity, answer_form, relation, missing
    columns: dict = field(default_factory=dict)       # extra typed row columns
    engine: dict = field(default_factory=dict)        # max_new, stop_ids, stop_text, batch, first_divergent, score_chunk
    read_arm: Callable | None = None  # optional arm-specific answer and additional scores


def run_study(model, study: Study, out: Path, run: dict) -> None:
    """Append the rows and scores of every unit not yet in `out`/rows.jsonl."""
    rows_path, scores_path = out / "rows.jsonl", out / "scores.jsonl"
    table.recover_unit(rows_path, scores_path)
    done = table.read(rows_path, "rows")
    seen, next_row = set(zip(*(done[c] for c in RESUME))), len(done)
    for u in study.units():
        if (u.id, *(u.columns.get(c, run.get(c)) for c in RESUME[1:])) in seen:
            continue
        recs, scores = unit_rows(model, study, u, run)
        for r in recs:
            r["row"], next_row = next_row, next_row + 1
            if shard := run.get("shard"):
                r["row_key"] = f'{run["model"]}/{run["config"]}/{shard}/{r["row"]}'
        for s in scores:
            row = recs[s.pop("i")]
            s["row"] = row["row"]
            if "row_key" in row:
                s["row_key"] = row["row_key"]
        table.append_unit(rows_path, scores_path, recs, scores, study.columns)


def _call(model, study, u, built, *, probe=False):
    """Engine results of [(arm, (patches, edges[, heads]))], each on its arm's prompt (default the unit's); one engine
    call per prompt length."""
    e = study.engine
    rows = [Row(patches=g[0], edges=g[1], heads=g[2] if len(g) > 2 else None, score=not probe,
                max_new=0 if probe else u.data.get("max_new"), prompt=list(a.prompt or u.prompt), prefix_kv=a.prefix_kv,
                continuations=list((a.candidates if a.candidates is not None else u.candidates).values()))
            for a, g in built]
    out = [None] * len(rows)
    for n in sorted({len(r.prompt) for r in rows}):
        idx = [i for i, r in enumerate(rows) if len(r.prompt) == n]
        year = next((rows[i].heads["year"] for i in idx if rows[i].heads), None)
        res = engine_run(model, [rows[i] for i in idx], max_new=e.get("max_new", 24), head_year=year,
                         stop_ids=e.get("stop_ids", model.stop_token_ids), stop_text=e.get("stop_text"), prefix=e.get("prefix"),
                         batch=e.get("batch", 64), token_logprobs=bool(e.get("first_divergent")),
                         **({"score_chunk": e["score_chunk"]} if "score_chunk" in e else {}))
        for i, r in zip(idx, res):
            out[i] = r
    return out


def unit_rows(model, study: Study, u: Unit, run: dict) -> tuple[list[dict], list[dict]]:
    arms = list(study.arms(u))
    if study.engine.get("native", True):
        arms = [NATIVE] + [a for a in arms if a.name != "native"]
    first, later = [a for a in arms if a.control_kind not in MEASURED], [a for a in arms if a.control_kind in MEASURED]
    write, missing, results = {}, {}, {}

    def key(a, name=None):
        return (name or a.name, a.columns.get("source_unit"))

    def build(a, target):
        rec = []
        got = a.build(rec, target)
        if isinstance(got, str):
            missing[key(a)] = got
            return None
        write[key(a)] = rec
        return a, got

    def call(built):
        results.update((key(a), res) for (a, _), res in zip(built, _call(model, study, u, built)))

    call([b for a in first if (b := build(a, None))])
    direct, multi = [], []
    for a in later:
        src = write.get(key(a, a.control_of))
        if not src:
            missing[key(a)] = f"no write record of {a.control_of}"
            continue
        (multi if joint(a) else direct).append((a, {"records": src}))
    built = [b for a, measured in direct if (b := build(a, measured))]
    for a, target in multi:
        write[key(a)], got = _match(model, study, u, a, target)
        built.append((a, got))
    call(built)
    recs, scores = [], []
    base = {**run, "unit": u.id, "subject": u.subject, "labels": u.labels, "question": "base", **u.columns}
    for a in arms:
        rec = write.get(key(a), [])
        ctrl = write.get(key(a, a.control_of)) if a.control_of else None
        norm = low.total_l2(rec) if rec else None
        target = low.total_l2(ctrl) if ctrl and a.control_kind in MEASURED else None
        row = {**base, **a.columns, "arm": a.name, "role": a.role, "control_of": a.control_of,
               "control_kind": a.control_kind, "seed": a.seed, "write_norm": norm, "write_target": target,
               "match_error": abs(norm - target) / target if target and norm is not None else None}
        res = results.get(key(a))
        if res is None:
            row["missing"] = missing.get(key(a), "not run")
        else:
            answer, extra = (study.read_arm(u, a, res) if study.read_arm else (study.read(u, res.tokens, res.done), []))
            row.update({"tokens": list(res.tokens), **answer})
            scores.extend(dict(i=len(recs), **s) for s in extra)
            cands = a.candidates if a.candidates is not None else u.candidates
            roles = lambda c: "|".join(r for r, x in u.labels.items() if x == c) or None
            scores += [{"i": len(recs), "kind": "full", "candidate": c, "value": float(v), "roles": roles(c)}
                       for c, v in zip(cands, res.scores or [])]
            if res.token_logprobs:
                scores += first_divergent(len(recs), cands, dict(zip(cands, res.token_logprobs)), roles,
                                          itertools.permutations(cands, 2))
        recs.append({k: v for k, v in row.items() if v is not None or k in ("missing",)})
    return recs, scores


def first_divergent(i, tokens: dict, logprobs: dict, roles, pairs) -> list[dict]:
    """Per ordered pair (a, b): log P of a's token at the first token where the candidates' token ids differ."""
    out = []
    for a, b in pairs:
        j = next((k for k, (p, q) in enumerate(zip(tokens[a], tokens[b])) if p != q), None)
        if j is not None:
            out.append({"i": i, "kind": "first_divergent", "candidate": a, "versus": b,
                        "value": float(logprobs[a][j]), "roles": roles(a)})
    return out


def _match(model, study, u, a, measured):
    """(write records, built) of a control on several layers whose total write is matched to `target`."""
    target = low.total_l2(measured["records"])
    hist, lam = [], 1.0
    for _ in range(ATTEMPTS):
        rec = []
        _call(model, study, u, [(a, a.build(rec, dict(measured, lam=lam)))], probe=True)
        hist.append((lam, low.total_l2(rec)))
        if target == 0 or abs(hist[-1][1] - target) / target <= low.TOLERANCE:
            break
        lam = low.next_joint_lambda(target, hist)
    rec = []
    best = low.joint_match(target, hist)["lam"] if target else 0.0
    return rec, a.build(rec, dict(measured, lam=best))


def estimate_tables(rows, scores, estimands: list, out: Path, *, B: int, seed: int, run: dict,
                    columns: dict | None = None) -> list[dict]:
    """Write the estimates and their units of the estimands on rows and scores (paths, rows read with the study's
    `columns`, or frames); an estimate of a model cell carries that model."""
    rows = rows if isinstance(rows, pd.DataFrame) else table.read(rows, "rows", columns)
    scores = scores if isinstance(scores, pd.DataFrame) else table.read(scores, "scores")
    est, units = estimate_rows(rows, scores, estimands, B=B, seed=seed, run=run)
    for r in est:
        r["model"] = r["by"].get("model", r.get("model"))
    table.write_estimates(out, est, units)
    return est


def run_info(cfg) -> dict:
    """study (the config group of the study, else the module's name), config and model of a run."""
    from hydra.core.hydra_config import HydraConfig
    try:
        study = HydraConfig.get().runtime.choices["study"].split("/")[0]
    except ValueError:   # composed outside src.run's entry
        study = cfg.study.module.rsplit(".", 1)[-1]
    return {"study": study, "config": cfg.study.name, "model": cfg.model.name}


def join_shards(shards, out: Path) -> None:
    """Materialize completed, subject-disjoint runs with globally unique numeric row IDs."""
    rows, scores, roster = [], [], []
    row_ids, subjects = {}, set()
    paths = [Path(p).resolve() for p in shards]
    if len(set(paths)) != len(paths) or out.resolve() in paths:
        raise ValueError("shard directories must be distinct from each other and the output")
    for path in paths:
        runs = read_json(path / "manifest.json")["runs"]
        finished = [r for r in runs if r.get("finished") and "run" in r["stages"]]
        if not finished or (path / "rows.pending").exists():
            raise ValueError(f"incomplete run shard: {path}")
        records = read_jsonl(path / "rows.jsonl")
        shard_roster = read_jsonl(path / "roster.jsonl")
        current = {r["subject"] for r in records} | {r["subject_id"] for r in shard_roster}
        if current & subjects:
            raise ValueError(f"subjects overlap across shards: {path}")
        subjects.update(current)
        first = len(rows)
        for r in records:
            key = r.get("row_key")
            if not key or key in row_ids:
                raise ValueError(f"missing or duplicate row_key in {path}: {key}")
            row_ids[key] = r["row"] = len(rows)
            rows.append(r)
        for s in read_jsonl(path / "scores.jsonl"):
            i = row_ids.get(s.get("row_key"), -1)
            if i < first:
                raise ValueError(f"orphan score in {path}: {s.get('row_key')}")
            scores.append({**s, "row": i})
        roster.extend(shard_roster)
    write_jsonl(out / "rows.jsonl", rows)
    write_jsonl(out / "scores.jsonl", scores)
    write_jsonl(out / "roster.jsonl", roster)


def estimate(cfg, out: Path, module=None) -> None:
    """The config's estimands on its rows (`inputs.rows`, else this run's; `inputs.scores`, else those beside them); the
    module may define COLUMNS (row types), TRANSFORM(rows, scores, cfg) -> (rows, scores) and AFTER(est, cfg, out)."""
    e = cfg.study
    if shards := e.inputs.get("shards"):
        if not OmegaConf.is_list(shards) or e.inputs.get("rows") or e.inputs.get("scores"):
            raise ValueError("study.inputs.shards must be a list and replaces inputs.rows and inputs.scores")
        join_shards(shards, Path(out))
    for key in ("rows", "scores"):
        source = e.inputs.get(key)
        if source and not Path(source).is_file():
            raise FileNotFoundError(f"study.inputs.{key}: {source}")
    path = Path(e.inputs.get("rows") or Path(out) / "rows.jsonl")
    if not e.estimands or not path.is_file() or not path.stat().st_size:   # nothing to estimate on
        return table.write_estimates(out, [], [])
    rows = table.read(path, "rows", getattr(module, "COLUMNS", None))
    scores = table.read(Path(e.inputs.get("scores") or path.with_name("scores.jsonl")), "scores")
    if hasattr(module, "TRANSFORM"):
        rows, scores = module.TRANSFORM(rows, scores, cfg)
    est = estimate_tables(rows, scores, OmegaConf.to_container(e.estimands, resolve=True), Path(out), B=int(e.B),
                          seed=int(e.seed), run=run_info(cfg))
    if hasattr(module, "AFTER"):
        module.AFTER(est, cfg, out)
