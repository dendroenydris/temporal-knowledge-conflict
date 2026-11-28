"""Load and validate intervention site configs."""
from __future__ import annotations

from pathlib import Path

import yaml

SITES_DIR = Path(__file__).resolve().parents[2] / "configs" / "sites"
LAYER_KEYS = ("band", "curve_layers", "injection_layers", "repair_layers", "rebinding_layers")


def load_sites(name: str, n_layers: int | None = None, directory: Path = SITES_DIR) -> dict:
    """Site config ``name`` (a file stem under configs/sites)."""
    path = Path(directory) / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no site config {path}: the layer sites of {name!r} are uncalibrated")
    cfg = yaml.safe_load(path.read_text())
    depth = cfg.get("n_layers")
    if n_layers is not None and depth is not None and depth != n_layers:
        raise ValueError(f"{path}: n_layers {depth} disagrees with the model's {n_layers}")
    depth = depth if depth is not None else n_layers
    if depth is not None:
        for key in LAYER_KEYS:
            bad = [l for l in cfg.get(key, []) if not 0 <= l < depth]
            if bad:
                raise ValueError(f"{path}: {key} layers {bad} outside [0, {depth})")
    return cfg
