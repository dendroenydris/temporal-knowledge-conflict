"""Resumable LoRA fits and adapter readouts, grouped by training block."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

import torch
from omegaconf import DictConfig, OmegaConf

from src.core import table
from src.methods.lora import (FitState, LoraRecipe, adapter_state, attach_lora, checkpointed_fit, detach_lora,
                              encode_examples, fit_lora, load_adapter_file, load_adapter_state)
from src.study.runner import first_divergent
from src.utils.formats import read_json


def training_config(run: Path) -> DictConfig:
    """Read the learning run that produced the checkpoints, skipping later estimate-only invocations."""
    for entry in reversed(read_json(run / "manifest.json")["runs"]):
        if "run" in entry.get("stages", ["run"]):
            return OmegaConf.create(entry["config"]["study"])
    raise ValueError(f"No training stage recorded in {run / 'manifest.json'}")


@dataclass
class Query:
    id: str
    text: str
    candidates: dict[str, str]                    # identity -> text as emitted (scored after the prompt)
    labels: dict = field(default_factory=dict)    # role -> identity
    unit: str = ""                                # sampling unit inside the block (the entity)
    form: str = ""                                # query kind: record, valid_time, undated, ...
    columns: dict = field(default_factory=dict)
    pairs: tuple = ()                             # (a, b) identity pairs scored at their first divergent token


@dataclass
class Fit:
    schedule: list[str]
    parent: str | None = None
    seed: int = 0
    records: list[dict] | None = None             # the fit's own records (default: the block's)
    save_at: tuple[int, ...] = ()
    resume: str | None = None                     # prefix fit in this block
    continue_from: Path | None = None             # finished checkpoint on another schedule
    answer_prefix: str = ""
    year_mask: bool = False


@dataclass
class Block:
    id: int
    seed: int                                     # LoRA initialisation
    records: list[dict]                           # record_id, question, answer
    fits: dict[str, Fit] = field(default_factory=dict)
    readouts: list[tuple] = field(default_factory=list)     # (adapter, queries[, split])
    inputs: dict[str, Path] = field(default_factory=dict)   # adapter name -> adapter.pt of another run
    columns: dict = field(default_factory=dict)


@dataclass(frozen=True)
class LearningStudy:
    name: str
    recipe: LoraRecipe
    read: Callable[[Query, str, bool], dict]      # (query, text, done) -> identity, answer_form, missing
    columns: dict = field(default_factory=dict)   # extra typed row columns
    engine: dict = field(default_factory=dict)    # max_new, batch, score_batch, checkpoint_every


class Learner:
    """One block's fresh adapter on the model; trains fits and writes readout rows into `out`."""

    def __init__(self, lm, study: LearningStudy, block: Block, out: Path, run: dict):
        self.lm, self.study, self.block, self.out, self.run = lm, study, block, Path(out), run
        self.model = attach_lora(lm, study.recipe, seed=block.seed)
        self.states = {"base": adapter_state(self.model)}

    def close(self):
        detach_lora(self.model)

    def dir(self, fit: str) -> Path:
        return self.out / "adapters" / f"block{self.block.id}" / fit

    def adapter(self, name: str) -> dict:
        if name not in self.states:
            fit, _, k = name.partition("@")
            if name in self.block.inputs:
                self.states[name] = load_adapter_file(self.block.inputs[name])
            elif (self.dir(name) / "adapter.pt").exists() or not k:
                self.train(name)
            else:
                self.adapter(fit)
                self.states[name] = load_adapter_file(self.dir(fit) / f"k{k}" / "adapter.pt")
        return self.states[name]

    def train(self, name: str, fit: Fit | None = None) -> dict:
        if fit is None and name not in self.block.fits:      # a finished segment of train_to
            self.states[name] = load_adapter_file(self.dir(name) / "adapter.pt")
            return self.states[name]
        fit = fit or self.block.fits[name]
        fit = replace(fit, records=fit.records or self.block.records)
        resume = self.dir(fit.resume) / "checkpoint.pt" if fit.resume else None
        parent, directory = fit.parent or "base", self.dir(name)
        start = self.adapter(parent)
        self.states[name] = fit_adapter(self.lm, self.model, directory, fit, self.study.recipe,
                                        start_state=start, resume_from=resume,
                                        checkpoint_every=self.study.engine.get("checkpoint_every", 8))
        return self.states[name]

    def readout(self, adapter: str, queries: list[Query], split: str | None = None, scored: bool = True) -> None:
        """Rows and scores of the queries under the adapter, unless written before."""
        rows_path, key = self.out / "rows.jsonl", (self.block.id, adapter, split)
        state = written(rows_path)
        if key in state["keys"] or not queries:
            return
        load_adapter_state(self.model, self.adapter(adapter))
        recs, scores = answers(self.lm, self.study, queries, scored)
        base = {**self.run, "block": self.block.id, "arm": adapter, "adapter": f"{self.block.id}/{adapter}",
                "role": "reference" if adapter == "base" else "treatment", "split": split, **self.block.columns}
        recs = [{k: v for k, v in {**base, **r, "row": state["n"] + i}.items() if v is not None}
                for i, r in enumerate(recs)]
        for s in scores:
            s["row"] = recs[s.pop("i")]["row"]
        table.append_unit(rows_path, self.out / "scores.jsonl", recs, scores, self.study.columns)
        state["keys"].add(key)
        state["n"] += len(recs)


_WRITTEN: dict[Path, dict] = {}


def written(rows_path: Path) -> dict:
    """keys: (block, adapter, split) of the readouts in rows.jsonl; n: its row count."""
    if rows_path not in _WRITTEN:
        table.recover_unit(rows_path, rows_path.with_name("scores.jsonl"))
        r = table.read(rows_path, "rows")
        _WRITTEN[rows_path] = {"keys": set(zip(r["block"], r["arm"], r["split"])), "n": len(r)}
    return _WRITTEN[rows_path]


@torch.no_grad()
def answers(lm, study: LearningStudy, queries: list[Query], scored: bool = True) -> tuple[list[dict], list[dict]]:
    """Greedy answers read by the study, and the candidate scores (unless not `scored`), of every query."""
    e = study.engine
    prompts = [list(lm.tokenize(q.text).input_ids) for q in queries]
    gens = lm.generate(prompts, e.get("max_new", 64), batch_size=e.get("batch", 32))
    jobs = [(i, c, lm.continuation_ids(p, t)) for i, (q, p) in enumerate(zip(queries, prompts))
            for c, t in q.candidates.items()] if scored else []
    terms = lm.padded_terms([prompts[i] for i, _, _ in jobs], [z for _, _, z in jobs], batch=e.get("score_batch", 16)) if jobs else []
    per = {}
    for (i, c, z), t in zip(jobs, terms):
        per.setdefault(i, {})[c] = (z, t)
    recs, scores = [], []
    for i, (q, g) in enumerate(zip(queries, gens)):
        read = study.read(q, g.text, g.stopped)
        recs.append({"unit": f"{q.unit}", "subject": q.unit, "form": q.form, "question": q.id, "labels": q.labels,
                     "text": g.text, "done": g.stopped, **q.columns, **read})
        roles = lambda c: "|".join(r for r, x in q.labels.items() if x == c) or None
        scores += [{"i": i, "kind": "full", "candidate": c, "value": float(sum(t)), "roles": roles(c)}
                   for c, (z, t) in per.get(i, {}).items()]
        for a, b in q.pairs:
            (za, ta), (zb, tb) = per[i][a], per[i][b]
            scores += first_divergent(i, {a: za, b: zb}, {a: ta, b: tb}, roles, ((a, b), (b, a)))
    return recs, scores


def run_blocks(lm, study: LearningStudy, blocks, out: Path, run: dict) -> None:
    """Every fit and readout of each block (fits are trained when a readout or a child needs them)."""
    for block in blocks:
        learner = Learner(lm, study, block, out, run)
        try:
            for name in block.fits:
                learner.adapter(name)
            for adapter, queries, *split in block.readouts:
                learner.readout(adapter, queries, *split)
        finally:
            learner.close()


def train_to(learner: Learner, fits: dict[str, Fit], points, probe: Callable[[str], list[Query]],
             decide: Callable[[int], dict | None]) -> dict:
    """Continue each fit through the probe points until `decide` returns a decision."""
    size, previous, decision = learner.study.recipe.update_size, None, None
    for u in points:
        for name, fit in fits.items():
            seg = f"{name}@{u}"
            learner.train(seg, Fit(fit.schedule[:u * size], fit.parent, fit.seed, fit.records,
                                   resume=f"{name}@{previous}" if previous else None))
            learner.readout(seg, probe(name), split="probe")
        previous, decision = u, decide(u)
        if decision is not None:
            break
    for name in fits:
        last = learner.dir(f"{name}@{previous}") / "adapter.pt"
        learner.dir(name).mkdir(parents=True, exist_ok=True)
        (learner.dir(name) / "adapter.pt").write_bytes(last.read_bytes())
        learner.states[name] = learner.states[f"{name}@{previous}"]
    return {**(decision or {}), "updates": previous}


def save_selection(out: Path, name: str, selection: dict) -> dict:
    path = Path(out) / "selections" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"name": name, **selection}, indent=1, default=str) + "\n")
    return selection


def selection(out: Path, name: str) -> dict | None:
    path = Path(out) / "selections" / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


# ---- the steps for studies with their own loop over adapters ----

def year_masked_labels(tokenizer, answer_ids, year, end_of_turn_id) -> tuple[list[int], int]:
    """Answer labels with every token overlapping the standalone `year` set to -100; the number of masked tokens."""
    body = [t for t in answer_ids if t != end_of_turn_id]
    text = tokenizer.decode(body)
    spans = [(m.start(), m.end()) for m in re.finditer(r"(?<!\d)%d(?!\d)" % int(year), text)]
    labels = list(answer_ids)
    if not spans:
        return labels, 0
    ends = [len(tokenizer.decode(body[:i + 1])) for i in range(len(body))]
    masked = []
    for i, tok in enumerate(body):
        start = ends[i - 1] if i else 0
        if any(start < b and a < ends[i] for a, b in spans):
            labels[i] = -100
            masked.append(tokenizer.decode([tok]))
    if "".join(masked).replace(" ", "") != str(int(year)) * len(spans):
        raise ValueError(f"year mask mismatch: {masked!r} vs {year}")
    return labels, len(masked)


def examples(lm, fit: Fit) -> dict:
    """The encoded training examples of a fit: the answer after `answer_prefix`, with year labels masked."""
    recs = [{"record_id": r["record_id"], "question": r["question"], "answer": fit.answer_prefix + r["answer"]}
            for r in fit.records]
    out = encode_examples(lm, recs)
    if not fit.year_mask:
        return out
    for r in fit.records:
        prompt, answer = out[r["record_id"]]
        labels, n = year_masked_labels(lm.tokenizer, answer, r["year"], lm.end_of_turn_id)
        if r.get("kind") == "statement" and n == 0:
            raise ValueError(f"dated statement {r['record_id']} has no year token to leave out of the loss")
        out[r["record_id"]] = (prompt, answer, labels)
    return out


def fit_adapter(lm, model, directory: Path, fit: Fit, recipe: LoraRecipe, *, start_state=None, resume_from=None,
                checkpoint_every: int = 8) -> dict:
    """Train or resume a fit and return the final adapter state."""
    return checkpointed_fit(directory, model, examples(lm, fit), fit.schedule, recipe, seed=fit.seed,
                            start_state=start_state, checkpoint_every=checkpoint_every, snapshots=tuple(fit.save_at),
                            resume_from=resume_from, continue_from=fit.continue_from)


class _Stop(Exception):
    pass


def fit_with_checks(lm, model, fit: Fit, recipe: LoraRecipe, *, start_state, checkpoint: Path, at: set[int],
                    check: Callable[[int], bool]) -> None:
    """Fit with resumable checkpoints at the updates where `check` can stop training."""
    resume = FitState(**torch.load(checkpoint, map_location="cpu", weights_only=False)) if checkpoint.exists() else None

    def on_update(u, loss, snapshot):
        if u in at:
            stop = check(u)
            torch.save(vars(snapshot()), checkpoint)
            if stop:
                raise _Stop
    try:
        fit_lora(model, examples(lm, fit), fit.schedule, recipe, seed=fit.seed, start_state=start_state, resume=resume,
                 on_update=on_update)
    except _Stop:
        pass
    checkpoint.unlink(missing_ok=True)


def closed_readout(lm, queries: list[dict], *, score_batch: int = 16, answer_prefix: str = "", scored: bool = True,
                   max_new: int = 64, batch: int = 32) -> list[dict]:
    """Read greedy answers against a closed candidate list and optionally score every candidate."""
    from src.core.answer.candidates import read_closed_answer
    with torch.no_grad():
        prompts = [list(q["prompt_ids"]) if "prompt_ids" in q else list(lm.tokenize(q["text"]).input_ids) for q in queries]
        gens = lm.generate([lm.tokenize(q["text"]) for q in queries], max_new, batch_size=batch)
        rows = []
        for q, g in zip(queries, gens, strict=True):
            parsed = read_closed_answer(g.text, q["candidates"], decade=q["kind"] == "binding")
            prediction = parsed["value"] if not g.truncated and not g.forbidden_token else None
            digits = q.get("identifier_digits")
            if digits is not None and prediction is not None and not re.fullmatch(rf"Person [0-9]{{{digits}}}", prediction):
                prediction = None
            rows.append({**q, "generation": {"raw_text": g.text, "generated_ids": list(g.token_ids), "truncated": g.truncated,
                                             "technical_failure": g.forbidden_token},
                         "prediction": prediction, "parser": parsed, "valid": prediction is not None,
                         "technical_failure": bool(g.forbidden_token),
                         "correct": prediction == q["gold"] if q["gold"] is not None else False,
                         "intrusion": prediction in q["candidates"] and q["gold"] is not None and prediction != q["gold"]})
        if scored:
            jobs = [(i, c, lm.continuation_ids(prompts[i], answer_prefix + c)) for i, q in enumerate(queries)
                    for c in q["candidates"]]
            terms = lm.padded_terms([prompts[i] for i, _, _ in jobs], [z for _, _, z in jobs], batch=score_batch)
            for (i, c, _), t in zip(jobs, terms):
                rows[i].setdefault("scores", {})[c] = float(sum(t))
    return rows
