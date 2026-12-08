"""Prompt-only studies: batched native answers, written as rows and scores, and their estimates. Jobs with the same
prompt and cap share one generation; jobs with the same prompt and candidates share one scoring forward."""
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from omegaconf import OmegaConf

from src.core import table
from src.study.runner import estimate_tables


@dataclass
class TextJob:
    prompt: str
    columns: dict                                     # row columns of the job
    read: object                                      # (text, done, missing, candidate scores) -> row columns
    candidates: dict = field(default_factory=dict)    # identity -> continuation scored in full
    max_new: int = 64                                 # 0: score only


def run_text(model, jobs, out, run, *, batch, extra):
    """Write rows.jsonl and scores.jsonl of the jobs (one native row each) and return them; a prompt that does not fit
    the context with its cap is a missing row."""
    prompts = {text: model.tokenize(text) for text in dict.fromkeys(j.prompt for j in jobs)}
    context = model.hf_model.config
    limit = getattr(getattr(context, "text_config", context), "max_position_embeddings", None)
    valid = lambda j: limit is None or len(prompts[j.prompt].input_ids) + model.new_tokens(j.max_new) <= limit
    groups = defaultdict(dict)
    for j in jobs:
        if j.max_new and valid(j):
            groups[j.max_new][j.prompt] = prompts[j.prompt]
    generated = {}
    for cap, group in groups.items():
        keys = sorted(group, key=lambda text: len(group[text].input_ids))
        generated.update(zip(((cap, text) for text in keys),
                             model.generate([group[text] for text in keys], cap, batch_size=batch)))
    banks = dict.fromkeys((j.prompt, tuple(j.candidates.values())) for j in jobs if valid(j) and j.candidates)
    scores = model.score_continuations([prompts[text] for text, _ in banks],
                                       [list(bank) for _, bank in banks]) if banks else []
    scored = dict(zip(banks, scores))
    rows, values = [], []
    for i, j in enumerate(jobs):
        g = generated.get((j.max_new, j.prompt))
        text, done = (g.text, g.stopped) if g else ("", False)
        missing = ("context overflow" if not valid(j) else "mode violation" if g and g.forbidden_token else None)
        scores = scored.get((j.prompt, tuple(j.candidates.values())), ())
        bank = {c: s.sum_logprob for c, s in zip(j.candidates, scores)}
        r = {**run, "row": i, "question": "base", "arm": "native", "role": "native",
             **j.columns, **j.read(text, done, missing, bank), "missing": missing}
        rows.append(r)
        values += [{"row": i, "kind": "full", "candidate": c, "value": s.sum_logprob,
                    "roles": "|".join(k for k, v in r.get("labels", {}).items() if v == c) or None}
                   for c, s in zip(j.candidates, scores)]
    table.write(out / "rows.jsonl", rows, "rows", extra)
    table.write(out / "scores.jsonl", values, "scores")
    return rows, values


def write_estimates(cfg, out, run, transform=None, *, extra_estimands=()):
    """The estimate stage of a prompt-only study (`transform(rows, scores)` derives the rows the estimands read);
    ratios are over answer rows (per_unit rows) unless the estimand says otherwise."""
    e = cfg.study
    path = Path(e.inputs.rows) if e.inputs.get("rows") else out / "rows.jsonl"
    if not path.is_file():
        raise FileNotFoundError(path)
    rows, scores = table.read(path, "rows"), table.read(path.with_name("scores.jsonl"), "scores")
    if transform:
        rows, scores = transform(rows, scores)
    specs = [{**s, "params": {"per_unit": "rows", **s.get("params", {})}} if s.get("statistic") == "ratio" else s
             for s in [*OmegaConf.to_container(e.estimands, resolve=True), *extra_estimands]]
    estimate_tables(rows, scores, specs, out, B=e.B, seed=e.seed, run=run)
