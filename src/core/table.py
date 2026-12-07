"""The three tables of a run (rows, scores, estimates) as JSONL, read as pandas frames; columns are checked against
the schemas, and a study adds typed columns through `extra`."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.utils.formats import dumps, read_jsonl

S, I, F, B, D, L = str, int, float, bool, dict, list    # D: a JSON object, L: a JSON list

ROWS = {
    "row": I, "row_key": S, "shard": S, "state_id": S, "study": S, "config": S, "model": S, "adapter": S, "block": I,
    "unit": S, "subject": S, "history": S, "scenario": S, "fold": I, "split": S, "stratum": S,
    "question": S, "form": S, "time": I, "time_expr": S, "context": S, "labels": D,
    "arm": S, "role": S, "control_of": S, "control_kind": S, "op": S, "layer": S, "span": S, "frame": S, "heads": S,
    "source": S, "source_unit": S, "source_time": I, "strength": F, "seed": I,
    "write_norm": F, "write_target": F, "match_error": F,
    "text": S, "tokens": L, "done": B, "answer_form": S, "identity": S, "identities": L, "relation": S, "category": S, "landing_time": I, "missing": S,
}
SCORES = {"row": I, "row_key": S, "kind": S, "layer": I, "candidate": S, "versus": S, "roles": S, "value": F}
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
    _append(path, records)


def _append(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def append_unit(rows_path: Path, scores_path: Path, rows: list[dict], scores: list[dict],
                extra: dict | None = None) -> None:
    """Append both tables, recording where to roll back if the process stops."""
    check(rows, "rows", extra)
    check(scores, "scores")
    pending = rows_path.with_suffix(".pending")
    pending.parent.mkdir(parents=True, exist_ok=True)
    temp = pending.with_suffix(".pending.tmp")
    temp.write_text(json.dumps([p.stat().st_size if p.exists() else 0 for p in (rows_path, scores_path)]))
    temp.replace(pending)
    _append(scores_path, scores)
    _append(rows_path, rows)
    pending.unlink()


def recover_unit(rows_path: Path, scores_path: Path) -> None:
    """Discard either table's partial append before reading completed units."""
    pending = rows_path.with_suffix(".pending")
    if pending.exists():
        row_size, score_size = json.loads(pending.read_text())
        for path, size in ((rows_path, row_size), (scores_path, score_size)):
            if path.exists():
                with path.open("r+b") as f:
                    f.truncate(size)
        pending.unlink()


def write(path: Path, records: list[dict], table: str, extra: dict | None = None) -> None:
    Path(path).unlink(missing_ok=True)
    append(Path(path), records, table, extra)


def read(path: Path, table: str, extra: dict | None = None) -> pd.DataFrame:
    """The table with every schema and `extra` column present (absent ones as None); integer columns keep integers."""
    recs = read_jsonl(path, missing_ok=True)
    if table == "rows":
        for r in recs:
            # Earlier census runs could endorse a name in a truncated generation.
            if r.get("presentation_class") is not None and "truncated" in (r.get("answer_form"), r.get("category")):
                r.update(presentation_class="technical", technical=True, endorsed=[])
    df = pd.DataFrame.from_records(recs)
    schema = {**SCHEMAS[table], **(extra or {})}
    for c in schema:
        if c not in df.columns:
            df[c] = None
    df = df.astype(object).where(df.notna(), None)
    for c, t in schema.items():
        if t is I and df[c].map(lambda v: isinstance(v, float)).any():
            # pandas may already have rounded large seeds in an integer column with missing values.
            df[c] = pd.Series([None if pd.isna(r.get(c)) else int(r[c]) for r in recs], index=df.index, dtype=object)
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
