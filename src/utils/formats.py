"""Byte-exact encodings (JSON, JSONL, CSV) of every data artifact and output; every JSON writer goes through `dumps`,
which writes a non-finite number as null (strict JSON readers reject NaN tokens)."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path


def _nulled(value):
    if isinstance(value, dict):
        return {k: _nulled(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_nulled(v) for v in value]
    if isinstance(value, float) or getattr(value, "dtype", None) is not None and getattr(value, "ndim", 1) == 0:
        try:
            return value if math.isfinite(float(value)) else None
        except (TypeError, ValueError):
            return value
    return value


def dumps(value, **kwargs) -> str:
    """json.dumps with non-finite numbers written as null (keyword arguments as json.dumps)."""
    try:
        return json.dumps(value, **kwargs, allow_nan=False)
    except ValueError:
        return json.dumps(_nulled(value), **kwargs, allow_nan=False)


def jsonl_bytes(rows, *, sort_keys: bool) -> bytes:
    """One compact JSON object per line, UTF-8, non-ASCII kept literal."""
    return "".join(dumps(row, ensure_ascii=False, sort_keys=sort_keys) + "\n" for row in rows).encode("utf-8")


def json_bytes(value) -> bytes:
    """Pretty JSON document: indent 2, sorted keys, trailing newline."""
    return (dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def write_json(path, value) -> None:
    """Pretty JSON document (json_bytes), parent directories created."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json_bytes(value))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path, *, missing_ok: bool = False) -> list[dict]:
    """Records of a jsonl file, blank lines skipped; [] for a missing file when ``missing_ok``."""
    if missing_ok and not Path(path).exists():
        return []
    return list(iter_jsonl(path))


def iter_jsonl(path):
    """Stream records of a JSONL file, skipping blank lines."""
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path, rows, *, sort_keys: bool = False) -> None:
    """One JSON object per line, non-ASCII kept literal, parent directories created."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(dumps(row, ensure_ascii=False, sort_keys=sort_keys) + "\n")


def append_jsonl(path, record: dict) -> None:
    """``record`` appended as one line and flushed at once, so an interrupted run keeps every finished record."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a") as handle:
        handle.write(dumps(record) + "\n")
        handle.flush()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    """sha256 of a file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def csv_bytes(rows: list[dict]) -> bytes:
    """Header from the first row's keys; csv module defaults (CRLF line ends, str() values)."""
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")
