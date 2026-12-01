"""The entry point: ``python -m src.run study=<type>/<name> [model=<model>] [key=value ...]`` or ``data=<step>``.

A study module defines ``STAGES`` (name -> function(cfg, out_dir); "estimate" defaults to src.study.runner.estimate).
A run writes into ``<paths.output_dir>/study/<family>/<name>/<model>/<timestamp>/`` (or ``study.out_dir``), appends its entry
to ``manifest.json`` there and is recorded as the newest run (``LATEST``)."""
from __future__ import annotations

import functools
import importlib
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from src import build_data, model_settings
from src.study.plans import NothingSelected
from src.utils.formats import dumps, read_json, sha256_bytes, sha256_file
from src.utils.paths import latest_run, mark_latest, project_root, study_run

Stage = Callable[[DictConfig, Path], None]
UNIT_OUTPUTS = {"run": "rows.jsonl", "audit": "rows.jsonl", "cues": "rows.jsonl", "evaluate": "rows.jsonl",
                "subject_swap": "rows.jsonl", "sample": "unresolved-sample.jsonl", "candidate_sites": "sites/rows.jsonl"}


def run(cfg: DictConfig) -> Path:
    """Run the data step or study ``cfg`` selects; returns its output directory."""
    chosen = [k for k in ("data", "study") if cfg.get(k) is not None]
    if len(chosen) > 1:
        raise ValueError(f"choose one of data=<step> or study=<type>/<name>; got {chosen}")
    if cfg.get("data") is not None:
        build_data.run(cfg.data.step, OmegaConf.to_container(cfg.data, resolve=True))
        return Path(cfg.data.output_dir)
    if cfg.get("study") is not None:
        return run_study(cfg)
    raise ValueError("nothing to run: pass data=<step> or study=<type>/<name>")


def run_study(cfg: DictConfig) -> Path:
    study = cfg.study
    from src.study.runner import estimate
    module = importlib.import_module(study.module)
    stages: Mapping[str, Stage] = {"estimate": functools.partial(estimate, module=module), **module.STAGES}
    selected = list(study.stages)
    unknown = [name for name in selected if name not in stages]
    if unknown:
        raise ValueError(f"{study.module} has no stage {unknown}; it defines {list(stages)}")
    study_name = study.get("name") or study.module.rsplit(".", 1)[-1]
    absent = model_settings.missing(study, cfg.model.name)
    if absent:
        raise SystemExit(model_settings.message(study_name, cfg.model.name, absent))
    out_dir = run_directory(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved = OmegaConf.to_container(cfg, resolve=True)
    entry = {"started": _now(), "stages": selected, "git": git_state(project_root()),
             "inputs": input_hashes(declared_inputs(resolved["study"])),
             "seeds": seeds(resolved), "config": resolved}
    allow_empty = study.get("allow_empty", False)
    for name in selected:
        try:
            stages[name](cfg, out_dir)
            if cfg.get("require_study_units") and not allow_empty and name in UNIT_OUTPUTS:
                rows = out_dir / study.get("unit_rows", UNIT_OUTPUTS[name])
                if not rows.is_file() or not rows.stat().st_size:
                    raise NothingSelected(f"no units produced ({rows.relative_to(out_dir)})")
        except NothingSelected as err:
            if not allow_empty:
                raise SystemExit(f"{study_name}, stage {name}: {err}") from None
    entry["finished"] = _now()
    _append_manifest(out_dir / "manifest.json", entry)
    base, run_dir = runs_base(cfg).resolve(), out_dir.resolve()
    if any(name != "estimate" for name in selected) and base in (run_dir, run_dir.parent):
        mark_latest(base, run_dir)
    return out_dir


def runs_base(cfg: DictConfig) -> Path:
    """The directory that holds the runs of this study and model."""
    node = cfg.study
    name = (HydraConfig.get().runtime.choices.study if HydraConfig.initialized()
            else node.get("name") or node.module.rsplit(".", 1)[-1])
    return Path(cfg.paths.output_dir) / "study" / name / cfg.model.name


def run_directory(cfg: DictConfig) -> Path:
    node = cfg.study
    if node.get("out_dir"):
        return Path(node.out_dir)
    return new_run_directory(runs_base(cfg))


def new_run_directory(root: Path) -> Path:
    base = root / datetime.now().strftime("%Y%m%d-%H%M%S")
    candidate, n = base, 1
    while candidate.exists():
        candidate, n = base.with_name(f"{base.name}-{n}"), n + 1
    return candidate


def declared_inputs(study: dict) -> dict:
    """The study's `inputs`, plus a subject partition file named under `pairs`, which also decides the results."""
    inputs = dict(study.get("inputs") or {})
    partition = (study.get("pairs") or {}).get("partition")
    if partition:
        inputs["pairs.partition"] = partition
    return inputs


def input_hashes(inputs):
    """sha256 of every declared input path, in the config's nesting; an absent path is recorded as "missing"."""
    if isinstance(inputs, dict):
        return {name: input_hashes(value) for name, value in inputs.items()}
    if isinstance(inputs, list):
        return [input_hashes(value) for value in inputs]
    if inputs is None:
        return None
    return sha256_path(Path(inputs)) if Path(inputs).exists() else "missing"


def sha256_path(path: Path) -> str:
    """sha256 of a file; for a directory, sha256 of its sorted ``<sha256>  <relative path>`` listing."""
    if path.is_file():
        return sha256_file(path)
    if not path.is_dir():
        raise FileNotFoundError(f"input not found: {path}")
    files = sorted(p for p in path.rglob("*") if p.is_file() and not p.name.startswith("."))
    listing = "".join(f"{sha256_file(p)}  {p.relative_to(path).as_posix()}\n" for p in files)
    return sha256_bytes(listing.encode())


def git_state(root: Path) -> dict:
    def git(*args):
        result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None
    try:
        commit = git("rev-parse", "HEAD") if (root / ".git").exists() else None
        status = git("status", "--porcelain") if commit else None
    except FileNotFoundError:
        commit = status = None
    return {"commit": commit or os.environ.get("TKC_COMMIT") or None,
            "dirty": None if status is None else bool(status)}


def reusable_config(config: dict) -> str:
    study = {k: v for k, v in config["study"].items() if k != "out_dir"}
    paths = {k: v for k, v in config["paths"].items() if k not in ("output_dir", "logs_dir")}
    return dumps({**config, "study": study, "paths": paths})


def manifest_matches(directory: Path, expected: str) -> bool:
    try:
        config = read_json(directory / "manifest.json")["runs"][-1]["config"]
        return reusable_config(config) == expected
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
        return False


def run_cached(cfg: DictConfig, artifact: str) -> Path:
    base = run_directory(cfg)
    canonical = base.resolve() == runs_base(cfg).resolve()
    if canonical:
        name = HydraConfig.get().runtime.choices.study
        current = study_run(Path(cfg.paths.output_dir) / "study", name, cfg.model.name)
    else:
        current = latest_run(base)
    expected = reusable_config(OmegaConf.to_container(cfg, resolve=True))
    candidates = [current]
    if not canonical or list(cfg.study.stages) == ["estimate"]:
        # These runs do not update the producer's LATEST.
        candidates.extend(p.parent for p in sorted(base.glob("*/manifest.json"), reverse=True))
    for candidate in candidates:
        if (candidate / artifact).is_file() and manifest_matches(candidate, expected):
            print(f"== {candidate} (already done, skipping)", file=sys.stderr)
            return candidate
    if base.is_dir() and any(base.iterdir()):
        OmegaConf.update(cfg, "study.out_dir", str(new_run_directory(base)), force_add=True)
    return run(cfg)


def seeds(config: Any, prefix: str = "") -> dict[str, Any]:
    """Every config value whose key is ``seed`` or ends in ``_seed``, by dotted path."""
    found = {}
    if isinstance(config, dict):
        for key, value in config.items():
            path = f"{prefix}{key}"
            if key == "seed" or str(key).endswith("_seed"):
                found[path] = value
            found |= seeds(value, path + ".")
    return found


def _append_manifest(path: Path, entry: dict) -> None:
    """Keys keep their order: the order of a config mapping can set the order of a stage's units."""
    runs = read_json(path)["runs"] if path.exists() else []
    path.write_text(dumps({"runs": [*runs, entry]}, indent=2, default=str) + "\n")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@hydra.main(version_base="1.3", config_path="../configs", config_name="run")
def main(cfg: DictConfig) -> None:
    artifact = os.environ.get("TKC_REUSE_ARTIFACT")
    print(run_cached(cfg, artifact) if artifact else run(cfg))


def _groups_from_environment(argv: list[str]) -> list[str]:
    """Apply TKC_SIZE alongside Hydra's positional overrides unless size is explicit."""
    size = os.environ.get("TKC_SIZE")
    if not size:
        return argv
    from hydra._internal.utils import get_args_parser
    overrides = get_args_parser().parse_args(argv[1:]).overrides
    if any(arg.startswith("size=") for arg in overrides):
        return argv
    index = argv.index(overrides[0], 1) if overrides else len(argv)
    return [*argv[:index], f"size={size}", *argv[index:]]


if __name__ == "__main__":
    sys.argv = _groups_from_environment(sys.argv)
    main()
