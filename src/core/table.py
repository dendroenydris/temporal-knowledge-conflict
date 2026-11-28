"""The three tables of a run (rows, scores, estimates) as JSONL, read as pandas frames; columns are checked against
the schemas, and a study adds typed columns through `extra`."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.utils.formats import dumps

S, I, F, B, D, L = str, int, float, bool, dict, list    # D: a JSON object, L: a JSON list

ROWS = {
    "row": I, "study": S, "config": S, "model": S, "adapter": S, "block": I,
    "unit": S, "subject": S, "history": S, "scenario": S, "fold": I, "split": S, "stratum": S,
    "question": S, "form": S, "time": I, "time_expr": S, "context": S, "labels": D,
    "arm": S, "role": S, "control_of": S, "control_kind": S, "op": S, "layer": S, "span": S, "frame": S, "heads": S,
    "source": S, "source_unit": S, "source_time": I, "strength": F, "seed": I,
    "write_norm": F, "write_target": F, "match_error": F,
    "text": S, "tokens": L, "done": B, "answer_form": S, "identity": S, "identities": L, "relation": S, "landing_time": I, "missing": S,
}
SCORES = {"row": I, "kind": S, "layer": I, "candidate": S, "versus": S, "roles": S, "value": F}
ESTIMATES = {
    "study": S, "config": S, "model": S, "estimand": S, "statistic": S, "value": S, "arm": S, "against": S, "by": D,
    "estimate": F, "lo": F, "hi": F, "level": F, "n_units": I, "n_rows": I, "n_missing": I, "unit": S, "B": I, "seed": I,
}
REQUIRED = {"rows": ("study", "model", "unit", "subject", "arm", "role"), "scores": ("row", "kind", "candidate", "value"),
            "estimates": ("estimand", "statistic")}
SCHEMAS = {"rows": ROWS, "scores": SCORES, "estimates": ESTIMATES}


def check(records: list[dict], table: str, extra: dict | None = None) -> None:
    """Raise on an unknown column, a missing required column or a value of the wrong type (None is always allowed)."""
    schema = {**SCHEMAS[table], **(extra or {})}
    for r in records:
        unknown = set(r) - set(schema)
        if unknown:
            raise ValueError(f"{table}: unknown columns {sorted(unknown)}")
        absent = [c for c in REQUIRED[table] if r.get(c) is None]
        if absent:
            raise ValueError(f"{table}: missing {absent} in {r}")
        for c, v in r.items():
            t = schema[c]
            if v is not None and not (isinstance(v, t) or (t is F and isinstance(v, int) and not isinstance(v, bool))):
                raise ValueError(f"{table}.{c}: {v!r} is not {t.__name__}")


def append(path: Path, records: list[dict], table: str, extra: dict | None = None) -> None:
    check(records, table, extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def write(path: Path, records: list[dict], table: str, extra: dict | None = None) -> None:
    Path(path).unlink(missing_ok=True)
    append(Path(path), records, table, extra)


def read(path: Path, table: str, extra: dict | None = None) -> pd.DataFrame:
    """The table with every schema and `extra` column present (absent ones as None); integer columns keep integers."""
    p = Path(path)
    recs = [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []
    df = pd.DataFrame.from_records(recs)
    schema = {**SCHEMAS[table], **(extra or {})}
    for c in schema:
        if c not in df.columns:
            df[c] = None
    df = df.astype(object).where(df.notna(), None)
    for c, t in schema.items():
        if t is I and df[c].map(lambda v: isinstance(v, float)).any():
            df[c] = pd.Series([int(v) if isinstance(v, float) else v for v in df[c]], index=df.index, dtype=object)
    return df


def write_estimates(out: Path, estimates: list[dict], units: list[dict], extra: dict | None = None) -> None:
    """estimates.jsonl and estimate_units.jsonl of a run."""
    write(Path(out) / "estimates.jsonl", estimates, "estimates", extra)
    (Path(out) / "estimate_units.jsonl").write_text("".join(dumps(u) + "\n" for u in units))


def score_bank(scores: pd.DataFrame, kind: str = "full") -> dict:
    """{row: {candidate: value}} of the scores of one kind."""
    bank = {}
    for r, c, v in scores.loc[scores["kind"] == kind, ["row", "candidate", "value"]].itertuples(index=False):
        bank.setdefault(r, {})[c] = v
    return bank
