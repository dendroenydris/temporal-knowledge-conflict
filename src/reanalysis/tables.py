"""Read study tables and write reanalysis estimates."""
from pathlib import Path

from omegaconf import OmegaConf

from src.core import table
from src.core.stats import estimate_row as estimate


def read(path, kind="rows"):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    return table.read(path, kind)


def cells(rows, columns=("model", "form")):
    for key, frame in rows.groupby(list(columns), sort=False, dropna=False):
        yield dict(zip(columns, key)), frame


def config(node):
    return OmegaConf.to_container(node, resolve=True)


def write(out, estimates, *, extra=None, units=()):
    table.write_estimates(out, estimates, list(units), extra)
