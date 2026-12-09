"""Project locations: the root holds a ``.project-root`` marker; ``configs/paths/default.yaml`` names each location
(``TKC_<KEY>`` overrides it). A run below ``<base>`` names itself in the text file ``<base>/LATEST``."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from omegaconf import OmegaConf


def project_root(start: Path | None = None) -> Path:
    here = (start or Path(__file__)).resolve()
    for directory in (here, *here.parents):
        if (directory / ".project-root").exists():
            return directory
    raise FileNotFoundError(f"no .project-root above {here}")


def under_root(value: str, root: Path | None = None) -> str:
    """``value`` as an absolute path; a relative value is taken from the repository root."""
    path = Path(value).expanduser()
    return str(path if path.is_absolute() else (root or project_root()) / path)


LATEST = "LATEST"


def latest_run(base) -> Path:
    """The newest run below ``base`` named in ``base/LATEST``; ``base`` itself when there is no such file (a run written
    straight into ``base``, as the reproduce scripts do)."""
    base = Path(base)
    pointer = base / LATEST
    return base / pointer.read_text().strip() if pointer.is_file() else base


def study_run(root, study, model) -> Path:
    """Resolve a completed study from its family/name, including older flat output trees."""
    base = Path(root) / study / model
    current = latest_run(base)
    if "/" not in study or (current.is_dir() and (current != base or any(p.is_file() for p in base.iterdir()))):
        return current
    family, name = study.split("/")
    flat = Path(root) / name / model
    if not flat.is_dir():
        return base
    legacy = latest_run(flat)
    if name != "templates":
        return legacy
    # Both template studies wrote here. Select the most recent run of the requested module.
    manifests = sorted(flat.glob("*/manifest.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
    for path in (legacy / "manifest.json", *manifests):
        if path.is_file():
            runs = json.loads(path.read_text()).get("runs", [])
            if runs and runs[-1]["config"]["study"]["module"] == f"src.studies.{family}":
                return path.parent
    return base


def mark_latest(base: Path, run_dir: Path) -> None:
    """Record ``run_dir`` (``base`` or a directory directly below it) as the newest run of ``base``."""
    (base / LATEST).write_text(run_dir.relative_to(base).as_posix() + "\n")


def register_resolvers() -> None:
    """Make ``${project_root:}``, ``${under_root:...}`` and ``${latest:...}`` available to the configs."""
    if not OmegaConf.has_resolver("project_root"):
        OmegaConf.register_new_resolver("project_root", lambda: str(project_root()))
    if not OmegaConf.has_resolver("under_root"):
        OmegaConf.register_new_resolver("under_root", lambda value: under_root(str(value)))
    if not OmegaConf.has_resolver("latest"):
        OmegaConf.register_new_resolver("latest", lambda base: str(latest_run(base)))
    if not OmegaConf.has_resolver("study_run"):
        OmegaConf.register_new_resolver("study_run", lambda study, model, *, _root_: str(
            study_run(Path(_root_.paths.output_dir) / "study", study, model)))
    if not OmegaConf.has_resolver("first_file"):
        OmegaConf.register_new_resolver("first_file", lambda *paths: next((p for p in paths if Path(p).is_file()), paths[0]))


register_resolvers()

if __name__ == "__main__":
    print(study_run(*sys.argv[1:]))
