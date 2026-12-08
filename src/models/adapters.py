"""Load model families (`llama`, `ministral`, `qwen_hybrid`) into a `LanguageModel`."""
from __future__ import annotations

import importlib.util
import os
from typing import Mapping

import torch

from .language_model import ATTENTION, LINEAR_ATTENTION, LanguageModel

VISION_PREFIXES = ("model.vision_tower.", "model.multi_modal_projector.", "vision_tower.", "multi_modal_projector.")
MULTIMODAL_TEXT_KEYS = {r"^model\.language_model\.": "model.", r"^language_model\.model\.": "model.",
                        r"^language_model\.lm_head\.": "lm_head."}
QWEN_SKIPPED_PREFIXES = ("model.visual.", "mtp.")

# eager attention is what head edits and attention-weight reads need; plain generation and scoring may use the others
ATTENTION_IMPLEMENTATIONS = ("eager", "sdpa", "flash_attention_2")


def load_model(cfg: Mapping, *, weights: bool = True) -> LanguageModel:
    """Load the model described by a `configs/model/*.yaml` config (`weights=False` loads tokenizer only)."""
    cfg = _plain(cfg)
    if cfg["adapter"] not in ADAPTERS:
        raise ValueError(f"unknown model adapter {cfg['adapter']!r}")
    attention = cfg.get("attn_implementation", "eager")
    if attention not in ATTENTION_IMPLEMENTATIONS:
        raise ValueError(f"unknown attention implementation {attention!r}")
    if weights and attention == "flash_attention_2" and importlib.util.find_spec("flash_attn") is None:
        raise RuntimeError("flash_attention_2 needs the flash_attn package")
    if weights:
        torch.manual_seed(int(cfg.get("seed", 0)))
        hf_model, tokenizer = ADAPTERS[cfg["adapter"]](cfg)
        hf_model.eval()
        hf_model.requires_grad_(False)
        layers = hf_model.model.layers
        if cfg.get("n_layers") not in (None, len(layers)):
            raise ValueError(f"{cfg['name']}: expected {cfg['n_layers']} decoder layers, found {len(layers)}")
        layer_kinds = _layer_kinds(hf_model, len(layers))
    else:
        hf_model, tokenizer, layers, layer_kinds = None, load_tokenizer(cfg), (), ()
    return LanguageModel(
        hf_model=hf_model, tokenizer=tokenizer, layers=layers, layer_kinds=layer_kinds,
        end_of_turn_id=cfg["end_of_turn_id"], stop_token_ids=cfg["stop_token_ids"],
        system_message=cfg.get("system_message"), chat_template_kwargs=dict(cfg.get("chat_template_kwargs") or {}),
        forbidden_input_ids=list(cfg.get("forbidden_input_ids") or []),
        forbidden_generated_ids=list(cfg.get("forbidden_generated_ids") or []), name=cfg["name"],
        generation_cap=cfg.get("generation_cap"), raw_prompt=cfg.get("raw_prompt", False))


def load_tokenizer(cfg: Mapping):
    """The checkpoint's tokenizer alone (no weights)."""
    cfg = _plain(cfg)
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(cfg["checkpoint"], **_hub_kwargs(cfg), **dict(cfg.get("tokenizer_kwargs") or {}))


def _plain(cfg: Mapping) -> dict:
    """Resolve config to a plain dict so nested values reach transformers as lists/dicts."""
    try:
        from omegaconf import OmegaConf
    except ImportError:
        return dict(cfg)
    return OmegaConf.to_container(OmegaConf.create(cfg), resolve=True)


def _layer_kinds(hf_model, n_layers: int) -> list[str]:
    config = hf_model.config.get_text_config()
    types = getattr(config, "layer_types", None) or ["full_attention"] * n_layers
    return [LINEAR_ATTENTION if kind == "linear_attention" else ATTENTION for kind in types]


def _hub_kwargs(cfg: Mapping) -> dict:
    return {"revision": cfg["revision"], "local_files_only": bool(cfg.get("local_files_only", False)),
            "token": os.environ.get("HF_TOKEN") or None}


def _weights_kwargs(cfg: Mapping) -> dict:
    return {**_hub_kwargs(cfg), "dtype": getattr(torch, cfg["dtype"]), "attn_implementation": cfg["attn_implementation"],
            "device_map": {"": cfg.get("device", "cuda")}, "output_loading_info": True}


def _load_llama(cfg: Mapping):
    from transformers import AutoModelForCausalLM
    model, info = AutoModelForCausalLM.from_pretrained(cfg["checkpoint"], **_weights_kwargs(cfg))
    _check_loaded(info, skipped=())
    return model, load_tokenizer(cfg)


def _load_ministral(cfg: Mapping):
    from transformers import AutoConfig, AutoModelForCausalLM
    config = AutoConfig.from_pretrained(cfg["checkpoint"], **_hub_kwargs(cfg)).get_text_config()
    model, info = AutoModelForCausalLM.from_pretrained(cfg["checkpoint"], config=config, key_mapping=MULTIMODAL_TEXT_KEYS,
                                                       **_weights_kwargs(cfg))
    _check_loaded(info, skipped=VISION_PREFIXES)
    if any("vision_tower" in name or "multi_modal_projector" in name for name, _ in model.named_modules()):
        raise ValueError("the text decoder still holds vision modules")
    return model, load_tokenizer(cfg)


def _load_qwen_hybrid(cfg: Mapping):
    from transformers import Qwen3_5ForCausalLM
    _route_linear_attention_kernels_by_device()
    model, info = Qwen3_5ForCausalLM.from_pretrained(cfg["checkpoint"], **_weights_kwargs(cfg))
    _check_loaded(info, skipped=QWEN_SKIPPED_PREFIXES)
    return model, load_tokenizer(cfg)


_LINEAR_ATTENTION_KERNELS = ("causal_conv1d_fn", "causal_conv1d_update",
                             "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule")


def _route_linear_attention_kernels_by_device() -> None:
    """Route Gated-DeltaNet kernels to pure PyTorch on CPU tensors (flash-linear-attention is CUDA-only)."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as module
    for name in _LINEAR_ATTENTION_KERNELS:
        kernel = getattr(module, name, None)
        torch_path = getattr(kernel, "__wrapped__", None)
        if torch_path is None or getattr(kernel, "routes_by_device", False):
            continue

        def by_device(*args, _kernel=kernel, _torch_path=torch_path, **kwargs):
            tensor = next((a for a in (*args, *kwargs.values()) if isinstance(a, torch.Tensor)), None)
            return _kernel(*args, **kwargs) if tensor is None or tensor.is_cuda else _torch_path(*args, **kwargs)

        by_device.routes_by_device = True
        setattr(module, name, by_device)


def _check_loaded(info: Mapping, *, skipped: tuple[str, ...]) -> None:
    unexpected = [key for key in info.get("unexpected_keys", ()) if not key.startswith(skipped)]
    if info.get("missing_keys") or info.get("mismatched_keys") or unexpected:
        raise ValueError(f"checkpoint weights did not load exactly: missing {info.get('missing_keys')}, "
                         f"mismatched {info.get('mismatched_keys')}, unexpected {unexpected}")


ADAPTERS = {"llama": _load_llama, "ministral": _load_ministral, "qwen_hybrid": _load_qwen_hybrid}
