"""Project locations: the root holds a ``.project-root`` marker; ``configs/paths/default.yaml`` names each location
(``TKC_<KEY>`` overrides it). A run below ``<base>`` names itself in the text file ``<base>/LATEST``."""
from __future__ import annotations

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


register_resolvers()
