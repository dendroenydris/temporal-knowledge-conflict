"""Registry corrections, changes and archive rules learned by adapters or shown in context."""
from __future__ import annotations

from contextlib import contextmanager
from functools import partial
from pathlib import Path
import sys

from omegaconf import DictConfig

from src.core import table
from src.methods.lora import (LoraRecipe, adapter_scan, adapter_state, attach_lora, deterministic, detach_lora,
                              language_model, load_adapter_file, locate, put_adapter, run_blocks)
from src.scenarios import registry as reg
from src.study.learning import Fit, closed_readout, fit_adapter, save_selection, selection
from src.study.runner import estimate, run_info
from src.utils.formats import read_json, read_jsonl, write_json, write_jsonl

COLUMNS = {"world": str, "item": str, "version": str, "family": int, "updates": int, "fork": str, "period": str,
           "panel": str}
TARGET = {"correction": "B", "appointment": "A"}   # the holder the positive notice makes applicable


@contextmanager
def _attached(lm, recipe, seed: int):
    model = attach_lora(lm, recipe, seed=seed)
    try:
        yield model
    finally:
        detach_lora(model)


class Rows:
    """Append readout answers to rows.jsonl and scores.jsonl of a run."""

    def __init__(self, out: Path, run: dict):
        self.out, self.run, self.next = out, run, 0
        for f in ("rows.jsonl", "scores.jsonl"):
            (out / f).unlink(missing_ok=True)

    def add(self, answers: list[dict], *, block: int, item: str, world: str, adapter: str, form: str, **cols) -> None:
        recs, scores = [], []
        for r in answers:
            labels = {k: str(v) for k, v in (r.get("answer_space") or {}).items()}
            if r.get("gold") is not None:
                labels["gold"] = str(r["gold"])
            if {"A", "B"} <= labels.keys():
                labels["target"] = labels[TARGET[world]]
            year = r.get("year") if r.get("year") is not None else r.get("reference_year")
            family, gen = r.get("family", cols.get("family")), r.get("generation") or {}
            unit = ":".join(str(x) for x in (block, r["subject_id"], None if family is None else f"f{family}",
                                             cols.get("fork"), year) if x is not None)
            rec = {**self.run, "row": self.next, "adapter": adapter, "block": block, "unit": unit,
                   "subject": r["subject_id"], "scenario": "registry", "question": r["kind"],
                   "form": form, "time": year, "context": r.get("context"), "labels": labels,
                   "arm": r.get("arm") or cols.get("arm") or "native",
                   "role": "native" if adapter == "base" and not r.get("context") else "treatment",
                   "text": gen.get("raw_text"), "done": not gen.get("truncated"),
                   "identity": r.get("prediction"), "missing": "technical_failure" if r.get("technical_failure") else None,
                   "world": world, "item": item, "family": family, "panel": r.get("panel"),
                   "period": None if item != "archive_reference_rule" or year is None else "old" if year < 2000 else "new",
                   **{k: v for k, v in cols.items() if k not in ("family", "arm")}}
            recs.append({k: v for k, v in rec.items() if v is not None})
            scores += [{"row": self.next, "kind": "full", "candidate": c, "value": float(v),
                        "roles": "|".join(k for k, x in labels.items() if x == c) or None}
                       for c, v in (r.get("scores") or {}).items()]
            self.next += 1
        table.append(self.out / "rows.jsonl", recs, "rows", COLUMNS)
        if scores:
            table.append(self.out / "scores.jsonl", scores, "scores")


def _worlds(e) -> list[str]:
    return sorted(set(e.get("worlds") or ()) | {reg.WORLD[p] for p in (e.get("parts") or ())})


# ---- plan ----

def plan(cfg: DictConfig, out: Path) -> None:
    e = cfg.study
    closed = e.mode == "closed_book"
    worlds = e.worlds if closed else _worlds(e)
    params = ({"n_subjects": int(e.subjects), "phase": "closed_book",
               "acquisition_updates": max(e.acquisition.checkpoints), "version_updates": e.fork.updates}
              if closed else {"phase": e.phase, "notice_repeats": int(e.notice_repeats),
                              "acquisition_updates": int(e.fit_updates.acquisition),
                              "version_updates": e.fit_updates.notice_version})
    for block in run_blocks(e):
        sources = {world: reg.registry_block(world, block, **params) for world in worlds}
        for world, source in sources.items():
            write_json(out / f"sources/{world}/block{block}/plan.json", source)
        for item in (() if closed else e.get("parts") or ()):
            s = e.fit_updates
            write_json(out / f"{item}/block{block}/plan.json",
                       reg.learned_item_plan(item, sources[reg.WORLD[item]], fork_updates=int(s.fork),
                                             repair_updates=int(s.repair), archive_updates=int(s.archive)))


# ---- acquire ----

def _dose_dir(updates: int, step: int) -> str:
    return {step: "acquisition-first", 2 * step: "acquisition"}.get(updates, f"acquisition-{updates}")


def _acquired_dir(out: Path, saved, e, world: str, block: int) -> str:
    dose = read_json(locate(out, saved, f"sources/{world}/dose.json"))["updates"]
    return f"sources/{world}/block{block}/{_dose_dir(dose, int(e.fit_updates.acquisition))}"


def checkpoint_by_recall(curves: dict, policy) -> dict:
    """Earliest checkpoint where record recall and common control reach threshold in enough blocks."""
    passing = {u: sum(c[str(u)]["record"] >= policy.threshold and c[str(u)]["common"] >= policy.threshold
                      for c in curves.values()) for u in policy.checkpoints}
    chosen = next((u for u in policy.checkpoints if passing[u] >= policy.required_passes), None)
    return {"rule": "checkpoint_by_recall", "params": {"threshold": float(policy.threshold),
                                                       "required_passes": int(policy.required_passes),
                                                       "pass_counts": {str(u): n for u, n in passing.items()}},
            "chosen": chosen or int(policy.checkpoints[-1]), "read_from": "qualification readout", "passed": chosen is not None}


def _read_saved(lm, model, path, adapter, queries, **options):
    if not path.exists():
        put_adapter(model, adapter)
        write_jsonl(path, closed_readout(lm, queries, **options))
    return read_jsonl(path)


def _acquire_closed_book(e, lm, recipe, out: Path) -> None:
    checkpoints = [int(u) for u in e.acquisition.checkpoints]
    for world in e.worlds:
        curves = {}
        for block in run_blocks(e):
            root = out / f"sources/{world}/block{block}"
            src = read_json(root / "plan.json")
            acq, queries, curve = src["acquisition"], reg.closed_book_qualification_queries(src, limit=e.get("limit")), {}
            with _attached(lm, recipe, src["training_seed"]) as model:
                fit_adapter(lm, model, root / "acquisition", Fit(acq["sequence"], records=acq["records"],
                                                                 seed=src["training_seed"], save_at=tuple(checkpoints),
                                                                 answer_prefix=" "),
                            recipe, start_state=adapter_state(model), checkpoint_every=int(e.checkpoint_every))
                for u in checkpoints:
                    ckpt = root / f"acquisition/k{u}"
                    rows = _read_saved(lm, model, ckpt / "qualification.jsonl", ckpt / "adapter.pt", queries,
                                       score_batch=int(e.score_batch), answer_prefix=" ")
                    curve[str(u)] = {panel: sum(r["correct"] is True for r in rows if r["selection_panel"] == panel)
                                     / max(1, sum(r["selection_panel"] == panel for r in rows)) for panel in ("record", "common")}
            curves[str(block)] = curve
        save_selection(out / f"sources/{world}", "acquisition", checkpoint_by_recall(curves, e.acquisition))


def _acquisition_dose(lm, model, root: Path, src: dict, recipe, e, updates: int) -> dict:
    """Fit acquisition at `updates` (continuing from prior dose if > step) and return static readout rates."""
    acq, step = src["acquisition"], int(e.fit_updates.acquisition)
    d = root / _dose_dir(updates, step)
    fit_adapter(lm, model, d, Fit(acq["sequence"], records=acq["records"], seed=src["training_seed"],
                                  continue_from=None if updates == step else root / f"{_dose_dir(updates - step, step)}/checkpoint.pt"),
                recipe, start_state=adapter_state(model) if updates == step else None,
                checkpoint_every=int(e.checkpoint_every))
    rows = _read_saved(lm, model, d / "responses.jsonl", d / "adapter.pt",
                       [q for q in acq["queries"] if q["kind"].startswith("static_pc_")], scored=False)
    rates = reg.static_rates(rows)
    write_json(d / "static.json", rates)
    return rates


def _acquire_escalated(e, lm, recipe, out: Path) -> None:
    """Two doses, then step while pooled static readout misses thresholds up to acquisition_cap."""
    step = int(e.fit_updates.acquisition)
    for world in _worlds(e):
        doses = {}

        def dose(updates):
            doses[updates] = {}
            for block in run_blocks(e):
                root = out / f"sources/{world}/block{block}"
                src = read_json(root / "plan.json")
                with _attached(lm, recipe, src["training_seed"]) as model:
                    doses[updates][block] = _acquisition_dose(lm, model, root, src, recipe, e, updates)
        dose(step)
        dose(updates := 2 * step)
        while not reg.acquired(list(doses[updates].values()))["acquired"] and updates + step <= int(e.acquisition_cap):
            dose(updates := updates + step)
        attempts = [{"updates": k, **reg.acquired(list(v.values())), "blocks": v} for k, v in doses.items()]
        write_json(out / f"sources/{world}/dose.json", {"updates": updates, "acquired": attempts[-1]["acquired"],
                                                        "attempts": attempts})
        save_selection(out / f"sources/{world}", "acquisition",
                       {"rule": "escalate", "params": {"step": step, "cap": int(e.acquisition_cap)}, "chosen": updates,
                        "read_from": "static readout", "passed": attempts[-1]["acquired"]})


@deterministic
def acquire(cfg: DictConfig, out: Path) -> None:
    e = cfg.study
    (_acquire_closed_book if e.mode == "closed_book" else _acquire_escalated)(e, language_model(cfg.model),
                                                                              LoraRecipe.from_config(e.recipe), out)


# ---- run ----

def _fit_add(rows: Rows, lm, model, d: Path, payload: dict, recipe, e, *, seed: int, adapter: str, start_state=None,
             continue_from=None, scored: bool = True, prefix: str = "", **meta) -> None:
    """Fit records, read at intermediate/final updates, and append rows."""
    middle = tuple(int(u) for u in payload.get("evaluation_updates", ()))
    state = fit_adapter(lm, model, d, Fit(payload["sequence"], records=payload["records"], seed=seed, save_at=middle,
                                          answer_prefix=prefix, continue_from=continue_from),
                        recipe, start_state=start_state, checkpoint_every=int(e.checkpoint_every))
    for u, path, ad in [(u, d / f"eval-{u}.jsonl", d / f"k{u}/adapter.pt") for u in middle] + [
            (len(payload["sequence"]) // recipe.update_size, d / "responses.jsonl", None)]:
        ans = _read_saved(lm, model, path, ad or state, payload["queries"],
                          scored=scored, score_batch=int(e.score_batch), answer_prefix=prefix)
        rows.add(ans, adapter=adapter.format(u=u), updates=u, **meta)


def _run_closed_book(e, lm, recipe, out: Path, rows: Rows) -> None:
    for world in e.worlds:
        chosen = selection(out / f"sources/{world}", "acquisition")["chosen"]
        for block in run_blocks(e):
            root = out / f"sources/{world}/block{block}"
            src = read_json(root / "plan.json")
            start = load_adapter_file(root / f"acquisition/k{chosen}/adapter.pt")
            with _attached(lm, recipe, src["training_seed"]) as model:
                for cid, cond in src["conditions"].items():
                    queries = reg.closed_book_measurement_queries(src, cid, limit=e.get("limit"))
                    _fit_add(rows, lm, model, root / "forks" / cid.replace("::", "__"), {**cond, "queries": queries},
                             recipe, e, seed=src["training_seed"], adapter=f"{cid}@{{u}}", start_state=start, prefix=" ",
                             block=block, item="closed_book", world=world, form="closed_book",
                             version=cond["version"], arm=cond["arm"])
    rule = e.get("reference_rule")
    if not rule or not rule.get("plan"):
        return
    plans, chosen = read_json(Path(rule.plan))["blocks"], selection(out / "sources/appointment", "acquisition")["chosen"]
    for block in rule.blocks:
        spec, root = plans[block - 1], out / f"reference_rule/block{block:02d}"
        seed = spec["seeds"]["training_seed"]
        start = load_adapter_file(out / f"sources/appointment/block{block}/acquisition/k{chosen}/adapter.pt")
        with _attached(lm, recipe, seed) as model:
            for arm in ("RULE", "CONTROL"):
                payload = {"records": [{k: x[k] for k in ("record_id", "question", "answer")} for x in spec["records"][arm]],
                           "sequence": spec["sequence"][:recipe.update_size * int(rule.updates)] if rule.get("updates") else spec["sequence"],
                           "queries": reg.reference_rule_queries(spec, arm, limit=e.get("limit"))}
                _fit_add(rows, lm, model, root / arm, payload, recipe, e, seed=seed, adapter=f"{arm}@{{u}}",
                         start_state=start, prefix=" ", block=block, item="reference_rule", world="appointment",
                         form="reference_rule", arm=arm)


def _run_learned(e, lm, recipe, out: Path, rows: Rows) -> None:
    saved = e.inputs.get("acquisition")
    for item in e.parts:
        world = reg.WORLD[item]
        for block in run_blocks(e):
            root, p = out / f"{item}/block{block}", read_json(out / f"{item}/block{block}/plan.json")
            acquired = f"sources/{world}/block{block}/acquisition"
            start = load_adapter_file(locate(out, saved, f"{acquired}/adapter.pt"))
            with _attached(lm, recipe, p["seed"]) as model:
                if item == "appointment_notice":
                    _fit_add(rows, lm, model, root / "repair", p["repair"], recipe, e, seed=p["seed"], adapter="repair",
                             continue_from=locate(out, saved, f"{acquired}/checkpoint.pt"),
                             block=block, item=item, world=world, form="learned")
                    start = load_adapter_file(root / "repair/adapter.pt")
                for name, fork in p["forks"].items():
                    _fit_add(rows, lm, model, root / name, fork, recipe, e, seed=p["seed"] + 1, adapter=f"{name}@{{u}}",
                             start_state=start, block=block, item=item, world=world, form="learned", fork=name)


def _run_forks(e, lm, recipe, out: Path, rows: Rows) -> None:
    saved = e.inputs.get("acquisition")
    for block in run_blocks(e):
        src = read_json(out / f"sources/correction/block{block}/plan.json")
        start = load_adapter_file(locate(out, saved, _acquired_dir(out, saved, e, "correction", block) + "/adapter.pt"))
        with _attached(lm, recipe, src["training_seed"] + 1) as model:
            for name, fork in reg.fork_versions(src, e.fork_versions):
                _fit_add(rows, lm, model, out / f"correction/block{block}/forks/{name}", fork, recipe, e,
                         seed=src["training_seed"] + 1, adapter=f"{name}@{{u}}", start_state=start, scored=False,
                         block=block, item="forks", world="correction", form="forks",
                         arm=fork["arm"], version=fork["version"], family=fork["family"])


def _reader(e, out: Path, world: str, block: int, adapter: str) -> Path | None:
    """Adapter path for a visible-notice reader (None for the base model)."""
    if adapter == "base":
        return None
    if adapter == "unrelated":   # an adapter file, or a learning/contact_order run: its block-1 trunk
        path = Path(e.inputs.unrelated)
        return path if path.is_file() else path / f"adapters/block1/trunk-d{read_json(path / 'selections/acquisition.json')['dose']}/adapter.pt"
    if adapter == "acquisition":
        return locate(out, e.inputs.get("acquisition"), _acquired_dir(out, e.inputs.get("acquisition"), e, world, block) + "/adapter.pt")
    return locate(out, e.inputs.get("forks"), f"correction/block{block}/forks/{adapter.removeprefix('fork-')}--natural/adapter.pt")


def _run_visible(e, lm, recipe, out: Path, rows: Rows) -> None:
    jobs = [(b, w, a) for b in run_blocks(e) for w, ads in e.visible.items() if w in e.worlds for a in ads]

    def read_one(b, w, a):
        src = read_json(out / f"sources/{w}/block{b}/plan.json")
        answers = closed_readout(lm, reg.visible_queries(src, a, limit=e.get("limit")), score_batch=int(e.score_batch))
        rows.add(answers, block=b, item="visible", world=w,
                 adapter="natural_forks" if a.startswith("fork-") else a, form="registry")

    for b, w, a in jobs:
        if a == "base":
            read_one(b, w, a)
    if any(a != "base" for _, _, a in jobs):
        with adapter_scan(lm, recipe, seed=0) as load:
            for b, w, a in jobs:
                if a != "base":
                    load(_reader(e, out, w, b, a))
                    read_one(b, w, a)


RUNS = {"closed_book": _run_closed_book, "learned": _run_learned, "forks": _run_forks, "visible": _run_visible}


@deterministic
def run(cfg: DictConfig, out: Path) -> None:
    e = cfg.study
    RUNS[e.mode](e, language_model(cfg.model), LoraRecipe.from_config(e.recipe), out, Rows(out, run_info(cfg)))


STAGES = {"plan": plan, "acquire": acquire, "run": run, "estimate": partial(estimate, module=sys.modules[__name__])}
