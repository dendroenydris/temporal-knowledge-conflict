"""Local random decoders with a shared byte tokenizer."""
from typing import Mapping
from unittest.mock import patch

import torch

from src.models.adapters import ADAPTERS, _route_linear_attention_kernels_by_device, load_model

TINY_CHAT_TEMPLATE = ("{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}<|end|>{% endfor %}"
                      "{% if add_generation_prompt %}<|assistant|>{% endif %}")
TINY_SPECIAL_TOKENS = ("<|end|>", "<|system|>", "<|user|>", "<|assistant|>")

_BASE = {
    "adapter": "tiny", "dtype": "float32", "device": "cpu", "attn_implementation": "eager",
    "seed": 5, "weight_scale": 4.0, "end_of_turn_id": 256, "stop_token_ids": [256],
}
_SHAPE = {
    "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 4,
    "num_attention_heads": 2, "num_key_value_heads": 2, "max_position_embeddings": 512,
}
_HYBRID = {
    **_SHAPE, "kind": "qwen_hybrid", "num_hidden_layers": 8, "num_key_value_heads": 1,
    "head_dim": 32, "attn_output_gate": True, "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 8, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
    "linear_value_head_dim": 8, "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 2,
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25,
                        "mrope_interleaved": True, "mrope_section": [2, 1, 1]},
}
_MODELS = {
    "tiny": {"architecture": _SHAPE, "generation_cap": 8},
    "tiny_hybrid": {"architecture": _HYBRID},
}


def tiny(variant="tiny", **overrides):
    cfg = _BASE | {"name": variant} | _MODELS[variant] | overrides
    with patch.dict(ADAPTERS, {"tiny": build_model}):
        return load_model(cfg)


def build_model(cfg: Mapping):
    """Random weights scaled up so greedy paths differ across prompts and steps."""
    import transformers
    tokenizer = build_tokenizer(cfg)
    kind = cfg["architecture"].get("kind", "llama")
    shape = {**(cfg.get("family_architecture") or {}).get(kind, {}), **cfg["architecture"]}
    shape.pop("kind", None)
    shape["vocab_size"] = len(tokenizer)
    if kind == "llama":
        config, cls = transformers.LlamaConfig(**shape), transformers.LlamaForCausalLM
    elif kind == "ministral":
        config, cls = transformers.Ministral3Config(**shape), transformers.Ministral3ForCausalLM
    elif kind == "qwen_hybrid":
        if not hasattr(transformers, "Qwen3_5ForCausalLM"):
            raise ImportError(f"transformers {transformers.__version__} has no Qwen3.5")
        config, cls = transformers.Qwen3_5TextConfig(**shape), transformers.Qwen3_5ForCausalLM
        _route_linear_attention_kernels_by_device()
    else:
        raise ValueError(f"unknown tiny architecture {kind!r}")
    config._attn_implementation = cfg.get("attn_implementation", "eager")
    model = cls(config).to(getattr(torch, cfg.get("dtype", "float32")))
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.ndim > 1:
                parameter.mul_(float(cfg.get("weight_scale", 1.0)))
    return model.to(cfg.get("device", "cpu")), tokenizer


def _byte_characters() -> list[str]:
    """The printable stand-in character of each byte 0..255 used by byte-level BPE."""
    printable = {*range(33, 127), *range(161, 173), *range(174, 256)}
    extra = iter(range(256, 512))
    return [chr(b) if b in printable else chr(next(extra)) for b in range(256)]


def build_tokenizer(cfg):
    """Byte-level tokenizer without merges: one token per byte, exact offsets, lossless round trips."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    vocab = {char: i for i, char in enumerate(_byte_characters())}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
    tokenizer.add_special_tokens({"additional_special_tokens": list(TINY_SPECIAL_TOKENS), "eos_token": "<|end|>"})
    tokenizer.chat_template = TINY_CHAT_TEMPLATE
    return tokenizer

