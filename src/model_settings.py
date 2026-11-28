"""Check per-model study config settings (`python -m src.model_settings <type>/<name> <model>`)."""
from __future__ import annotations

import sys

from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import InterpolationResolutionError

from src.utils.paths import project_root

# maps keyed by model name read directly (interpolated maps are checked via OmegaConf resolution)
REQUIRED = ("band", "layers", "frame_bands", "layer_sites", "sites", "model_sites", "geometry",
            "donor_writes.comparators", "donor_writes.early_layer", "gain.model_keys", "joint.single",
            "materials.seed_keys")


def configured_models() -> set[str]:
    return {p.stem for p in (project_root() / "configs" / "model").glob("*.yaml")}


def missing(study: DictConfig, model: str) -> list[str]:
    """Dotted keys of the study's configuration without a setting for `model`."""
    models, raw = configured_models(), OmegaConf.to_container(study, resolve=False)
    interpolated = " ".join(v for v in raw.values() if isinstance(v, str))
    out = []
    for path in REQUIRED:
        if f"study.{path}." in interpolated:
            continue
        node = raw
        for key in path.split("."):
            node = node.get(key) if isinstance(node, dict) else None
        if isinstance(node, dict) and node and set(node) <= models and model not in node:
            out.append(path)
    for key in raw:
        if isinstance(raw[key], str) and "model.name" in raw[key] and key not in out:
            try:
                OmegaConf.select(study, key, throw_on_resolution_failure=True)
            except InterpolationResolutionError:
                out.append(key)
    return out


def message(name: str, model: str, keys: list[str]) -> str:
    return (f"study {name} has no settings for model {model}: {', '.join(keys)} "
            f"(add them to configs/study/{name}.yaml or configs/model_study/{model}/{name}.yaml)")


def main(argv: list[str]) -> int:
    from hydra import compose, initialize_config_dir
    name, model = argv
    if model not in configured_models():
        print(f"no model config configs/model/{model}.yaml", file=sys.stderr)
        return 1
    with initialize_config_dir(config_dir=str(project_root() / "configs"), version_base="1.3"):
        cfg = compose(config_name="run", overrides=[f"study={name}", f"model={model}"])
    keys = missing(cfg.study, model)
    if keys:
        print(message(name, model, keys), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
