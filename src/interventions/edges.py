"""Per-row attention-edge blocks via pre-hooks that set blocked entries of the explicit 4D causal mask to -inf."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from typing import Sequence

import torch

from src.models import ATTENTION
from src.models.language_model import UnsupportedOperation


@dataclass(frozen=True)
class PositionSet:
    """Fixed absolute positions, plus every position from ``prompt_length`` on when ``generated`` is set."""
    fixed: tuple[int, ...] = ()
    generated: bool = False

    def resolve(self, prompt_length: int, total: int) -> list[int]:
        return list(self.fixed) + (list(range(prompt_length, total)) if self.generated else [])

    def first(self, prompt_length: int) -> int:
        return min(list(self.fixed) + ([prompt_length] if self.generated else []), default=prompt_length)


@dataclass(frozen=True)
class EdgeBlock:
    """Queries may not attend to keys at layers [first_layer, end_layer)."""
    queries: PositionSet
    keys: PositionSet
    first_layer: int
    end_layer: int

    def covers(self, layer: int) -> bool:
        return self.first_layer <= layer < self.end_layer


def sliding_window(model):
    config = model.hf_model.config
    return getattr(getattr(config, "text_config", config), "sliding_window", None)


def causal_mask(batch: int, queries: int, total: int, device, dtype, *, window=None) -> torch.Tensor:
    """Additive causal mask for the last queries, retaining the native window if present."""
    distance = torch.arange(total - queries, total, device=device)[:, None] - torch.arange(total, device=device)
    blocked = distance < 0
    if window is not None:
        blocked |= distance >= window
    return torch.zeros((batch, 1, queries, total), device=device, dtype=dtype).masked_fill(
        blocked, torch.finfo(dtype).min)


def attention_module(model, layer: int):
    model.require_edge_blocks()
    if model.layer_kinds[layer] != ATTENTION:
        raise UnsupportedOperation(f"layer {layer} has no softmax attention to block")
    return model.mixer(layer)


class Blocking:
    """Context manager applying per-row edge blocks (`rows[b]`) via a growable [rows, size, size] mask stack."""

    def __init__(self, model, rows: Sequence[Sequence[EdgeBlock] | None], prompt_length: int):
        rows = [tuple(r or ()) for r in rows]
        stacks, cache = {}, {}

        def selection(sig, size, device):
            if (sig, size) not in cache:
                m = torch.zeros(size, size, dtype=torch.bool)
                for qs, ks in sig:
                    Q, K = qs.resolve(prompt_length, size), ks.resolve(prompt_length, size)
                    if Q and K:
                        m[torch.tensor(Q)[:, None], torch.tensor(K)[None, :]] = True
                cache[(sig, size)] = m.to(device)
            return cache[(sig, size)]

        n_layers = len(model.layers)
        with ExitStack() as hooks:
            for layer in range(n_layers):
                sigs = [tuple((b.queries, b.keys) for b in r if b.covers(layer)) for r in rows]
                if not any(sigs):
                    continue
                module = attention_module(model, layer)

                def pre(module, args, kwargs, sigs=sigs, layer=layer):
                    mask = kwargs.get("attention_mask")
                    if mask is None or mask.ndim != 4:
                        raise ValueError("edge blocks need an explicit 4D attention mask")
                    q, kv = mask.shape[-2], mask.shape[-1]
                    st = stacks.get(layer)
                    if st is None or st.shape[-1] < kv:
                        st = stacks[layer] = torch.stack([selection(s, kv + 128, mask.device) for s in sigs])
                    full = mask.expand(len(sigs), *mask.shape[1:]) if mask.shape[0] == 1 else mask
                    sel = st[:, kv - q:kv, :kv][:, None]
                    full = torch.where(sel & torch.isfinite(full), torch.full_like(full, float("-inf")), full)
                    return args, {**kwargs, "attention_mask": full}
                hooks.callback(module.register_forward_pre_hook(pre, with_kwargs=True).remove)
            self._hooks = hooks.pop_all()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._hooks.close()
