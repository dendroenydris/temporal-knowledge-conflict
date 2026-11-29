"""Resumable screening stages and the confirmation study their selections determine."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from src.core import table
from src.core.stats import estimate
from src.study.runner import Study, run_study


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
