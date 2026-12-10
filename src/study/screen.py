"""Resumable screening stages and the confirmation study their selections determine."""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from itertools import islice
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from src.core import table
from src.core.stats import estimate
from src.data.aliases import collision_key, surfaces
from src.study.runner import Study, run_study
from src.study.units import replay_answers
from src.utils.formats import append_jsonl, read_jsonl, write_json
from src.utils.hashing import seeded_order


@dataclass(frozen=True)
class Selection:
    name: str
    rule: str
    chosen: object
    params: dict = field(default_factory=dict)
    passed: bool = True

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1) + "\n")

    @classmethod
    def load(cls, path: Path) -> "Selection":
        return cls(**json.loads(Path(path).read_text()))


@dataclass(frozen=True)
class Screen:
    name: str
    study: Callable[[dict], Study]                  # earlier selections -> the screening study
    select: Callable[..., tuple[object, bool]]      # (rows, scores, estimates) -> (chosen, passed)
    rule: str = ""
    estimands: tuple = ()
    params: dict = field(default_factory=dict)
    scan: Callable | None = None  # optional windowed native screen, returns (chosen, passed)


def screen_confirm(model, screens: list[Screen], confirm: Callable[[dict], Study | None], out: Path, run: dict, *,
                   B: int = 10_000, seed: int = 0) -> dict[str, Selection]:
    """Run the screens in order, then the confirm study (in `out`/confirm) if every selection passed."""
    sel: dict[str, Selection] = {}
    for s in screens:
        d, saved = out / s.name, out / s.name / "selection.json"
        rule = s.rule or s.select.__name__
        if saved.exists():
            previous = Selection.load(saved)
            if (previous.name != s.name or previous.rule != rule
                    or json.dumps(previous.params, sort_keys=True) != json.dumps(s.params, sort_keys=True)):
                raise ValueError(f"{saved} was saved for a different screen name, rule or parameters; "
                                 "use a new output directory")
            sel[s.name] = previous
        else:
            if s.scan is not None:
                chosen, passed = s.scan(out)
            else:
                run_study(model, s.study(sel), d, run)
                rows, scores = table.read(d / "rows.jsonl", "rows"), table.read(d / "scores.jsonl", "scores")
                est = pd.DataFrame(estimate(rows, scores, list(s.estimands), B=B, seed=seed, run=run)[0]) if s.estimands else None
                chosen, passed = s.select(rows, scores, est)
            sel[s.name] = Selection(s.name, rule, chosen, dict(s.params), bool(passed))
            sel[s.name].save(saved)
        if not sel[s.name].passed:
            return sel
    st = confirm(sel)
    if st is not None:
        run_study(model, st, out / "confirm", run)
    return sel


def requalified(rows: pd.DataFrame, scores=None, est=None, *, role: str = "gold"):
    """Keep native rows naming the unit's role candidate."""
    n = rows[rows["arm"] == "native"]
    ok = n["identity"] == n["labels"].map(lambda d: (d or {}).get(role))
    keep = n[ok.fillna(False) & n["missing"].isna()]
    return {u: {"tokens": list(t or []), "identity": i} for u, t, i in zip(keep["unit"], keep["tokens"], keep["identity"])}, len(keep) > 0


def quota_screen(q, units, quotas, aligned, out, *, seed, max_new, batch, reference_ids=None):
    """Screen the selected focal references. Keep the full history for native peer checks."""
    path = out / "native-answers.jsonl"
    saved = {r["id"]: r for r in read_jsonl(path, missing_ok=True)}

    def generate(keys):
        answers = replay_answers(q, set(keys) - saved.keys(), q.read, max_new=max_new, batch=batch)
        for k, answer in answers.items():
            append_jsonl(path, {"id": k, **answer})
        saved.update(answers)

    def matches(k, g):
        return saved[k].get("identity") == g and not saved[k].get("missing")

    def literal(k, g):
        text = f" {collision_key(saved[k].get('text', ''))} "
        return any(f" {s} " in text for a in surfaces(q.dictionary["identities"][g]) if (s := collision_key(a)))

    pairs, counts, chosen = [], {}, {}
    for pid, quota in quotas.items():
        plan = {p["pair"]: p for p in units if p["pid"] == pid}
        peers = defaultdict(dict)
        for k, p in plan.items():
            peers[p["history"]][k] = p["holders"][0]
        focal = plan.keys() if reference_ids is None else plan.keys() & reference_ids
        order = iter(seeded_order(focal, seed, "screen", pid))
        native, qualified, screened, contrasts, niwa = set(), 0, 0, 0, 0
        target = len(focal) if quota is None else quota
        while qualified < target and (draw := list(islice(order, target - qualified))):
            screened += len(draw)
            generate(draw)
            fitting = [plan[k] for k in draw if matches(k, plan[k]["holders"][0])]
            history_keys = {k for p in fitting for k in peers[p["history"]]}
            generate(history_keys)
            native.update(history_keys.union(draw))
            eligible = [p for p in fitting if any(g != p["holders"][0] and matches(k, g)
                                                   for k, g in peers[p["history"]].items()) and aligned(p)]
            generate(p["keys"][1] for p in eligible)
            contrasts += len(eligible)
            for p in eligible:
                (a, b), (g, h) = p["keys"], p["holders"]
                if matches(b, h):
                    qualified += 1
                    niwa += literal(a, g) and literal(b, h) and any(
                        j != g and literal(k, j) for k, j in peers[p["history"]].items())
                    pairs.append(p)
                    chosen.update({a: saved[a], b: saved[b]})
        counts[pid] = dict(quota=quota, screened=screened, qualified=qualified,
                           quota_met=None if quota is None else qualified == quota,
                           yield_rate=qualified / screened if screened else None, pairs_niwa=niwa,
                           native_references_screened=len(native), contrast_aligned=contrasts, candidates=len(focal))
        write_json(out / "qualification.json", counts)
        write_json(out / "pairs.json", pairs)
        print(f"screen={pid} {counts[pid]}", flush=True)
    return chosen, bool(chosen)


def best_window(curves: pd.DataFrame, width: int) -> tuple[list[int], np.ndarray]:
    """Choose the width-layer window with the highest mean of unit means, earliest on ties."""
    c = curves.reindex(columns=range(int(curves.columns.max()) + 1)).to_numpy(float)
    with np.errstate(all="ignore"):
        U = np.stack([np.nanmean(c[:, s:s + width], 1) for s in range(c.shape[1] - width + 1)], 1)
        S = np.nanmean(U, 0)
    s = int(np.nanargmax(S))
    return list(range(s, s + width)), S


def top_k(est: pd.DataFrame, k: int, key: str) -> list:
    """The `key` values of the k cells with the largest estimate (ties: first in order)."""
    e = est.dropna(subset=["estimate"]).assign(_k=lambda d: d["by"].map(lambda b: b[key]))
    return list(e.sort_values("estimate", ascending=False, kind="stable")["_k"].head(k))
