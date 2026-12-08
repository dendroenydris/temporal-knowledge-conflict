"""Residual-stream hooks on decoder blocks: patches (add/set/map), state capture, truncated forwards, and output hooks."""
from __future__ import annotations

import contextlib
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Sequence

import torch
from torch import nn

from src.interventions.edges import Blocking, causal_mask, sliding_window

INPUT = "input"  # Patch.layer for the input of block 0 (the token embeddings) instead of a block output


@dataclass(frozen=True)
class Patch:
    """Per-row residual write at block `layer` (or INPUT) and absolute `positions` (`add`, `set`, or `map`)."""
    layer: int | str
    positions: tuple[int, ...]
    value: torch.Tensor | Callable
    mode: str = "add"

    def __post_init__(self):
        if self.mode not in ("add", "set", "map"):
            raise ValueError(f"unknown patch mode {self.mode!r}")
        object.__setattr__(self, "positions", tuple(int(p) for p in self.positions))

    def apply(self, h: torch.Tensor) -> torch.Tensor:
        if self.mode == "map":
            return self.value(h).to(h.dtype)
        v = self.value.to(device=h.device, dtype=h.dtype)
        return v.expand_as(h).clone() if self.mode == "set" else h + v


def device_of(model) -> torch.device:
    return next(model.hf_model.parameters()).device


def dtype_of(model) -> torch.dtype:
    return next(model.hf_model.parameters()).dtype


def _hidden(output):
    return output[0] if isinstance(output, tuple) else output


def _replace(output, hidden):
    return (hidden, *output[1:]) if isinstance(output, tuple) else hidden


class Patching:
    """Context manager applying per-row patches (`rows[b]`) on forwards covering their positions; `check_once()` verifies exact count."""

    def __init__(self, model, rows: Sequence[Sequence[Patch] | None], offset: int = 0):
        self.offset = offset
        self.applied: dict[tuple[int, int], int] = defaultdict(int)
        self.expected = {(b, i) for b, ps in enumerate(rows) for i in range(len(ps or ()))}
        by_layer = defaultdict(list)
        for b, ps in enumerate(rows):
            for i, p in enumerate(ps or ()):
                by_layer[p.layer].append((b, i, p))
        with contextlib.ExitStack() as hooks:
            for layer, items in by_layer.items():
                def hook(module, args, output, items=items):
                    h = _hidden(output)
                    h = self._apply(h, items)
                    return _replace(output, h)
                if layer == INPUT:
                    def pre(module, args, kwargs, items=items):
                        if args:
                            return (self._apply(args[0], items), *args[1:]), kwargs
                        return args, {**kwargs, "hidden_states": self._apply(kwargs["hidden_states"], items)}
                    hooks.callback(model.layers[0].register_forward_pre_hook(pre, with_kwargs=True).remove)
                else:
                    hooks.callback(model.layers[layer].register_forward_hook(hook).remove)
            self._hooks = hooks.pop_all()

    def _apply(self, h, items):
        q = h.shape[1]
        live = [(b, i, p) for b, i, p in items if max(p.positions) - self.offset < q]
        if not live:
            return h
        h = h.clone()
        for b, i, p in live:
            pos = [x - self.offset for x in p.positions]
            if min(pos) < 0:
                raise ValueError(f"patch positions {p.positions} precede the fed segment (offset {self.offset})")
            h[b, pos] = p.apply(h[b, pos])
            self.applied[(b, i)] += 1
        return h

    def check_once(self):
        if set(self.applied) != self.expected or any(v != 1 for v in self.applied.values()):
            raise AssertionError(f"each patch must be applied exactly once: {dict(self.applied)}")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._hooks.close()


def capture(model, prompts: Sequence[Sequence[int]], positions: Sequence[int] | Sequence[Sequence[int]], *,
            layers: Sequence[int] | None = None, patches: Sequence[Sequence[Patch] | None] | None = None, edges=None,
            include_input: bool = False, pad_id: int | None = None, causal: bool = False,
            width: int | None = None, attentions: list | None = None) -> torch.Tensor:
    """Capture [n_layers, B, |positions|, d] float32 block outputs from one no-cache forward under optional patches/edges/padding."""
    dev = device_of(model)
    rows = [list(p) for p in prompts]
    longest = max(len(r) for r in rows)
    if pad_id is None and (width is not None or any(len(r) != longest for r in rows)):
        raise ValueError("prompts of unequal length and a fixed width need pad_id")
    width = max(longest, width or 0)
    if pad_id is not None and (causal or (edges and any(edges))):
        raise ValueError("padded rows run under a 2D mask; the explicit causal mask needs equal lengths")
    ids = torch.tensor([r + [pad_id] * (width - len(r)) for r in rows], device=dev)
    P = [list(p) for p in positions] if len(positions) and hasattr(positions[0], "__len__") else [list(positions)] * len(rows)
    if len(P) != len(rows):
        raise ValueError("one position list per prompt")
    at = (torch.arange(len(rows), device=dev)[:, None], torch.tensor(P, device=dev))
    layers = list(range(len(model.layers))) if layers is None else list(layers)
    got = {}
    with contextlib.ExitStack() as stack, torch.no_grad():
        patching = None
        if patches:
            for prompt, edits in zip(rows, patches, strict=True):
                if any(pos < 0 or pos >= len(prompt) for edit in edits or () for pos in edit.positions):
                    raise ValueError("patch position outside its prompt")
            patching = stack.enter_context(Patching(model, patches))
        kw = {}
        if pad_id is not None:
            kw["attention_mask"] = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows], device=dev)
        if edges and any(edges):
            stack.enter_context(Blocking(model, edges, width))
        if causal or (edges and any(edges)):
            kw["attention_mask"] = causal_mask(len(ids), width, width, dev, dtype_of(model), window=sliding_window(model))
        for l in layers:
            stack.callback(model.layers[l].register_forward_hook(
                lambda m, a, o, l=l: got.__setitem__(l, _hidden(o)[at].detach().float())).remove)
        if attentions is not None:
            kw["output_attentions"] = True
        result = model.hf_model(input_ids=ids, use_cache=False, logits_to_keep=1, **kw)
        if patching is not None:
            patching.check_once()
        if missing := set(layers) - got.keys():
            raise RuntimeError(f"capture hooks did not run at layers {sorted(missing)}")
        if attentions is not None:
            attentions.extend(result.attentions)
        emb = model.hf_model.get_input_embeddings()(ids)[at].float() if include_input else None
    out = torch.stack([got[l] for l in layers])
    return torch.cat([emb[None], out]) if include_input else out


class _Stop(Exception):
    pass


class _PassThrough(nn.Module):
    def forward(self, hidden_states=None, *args, **kwargs):
        return hidden_states


def block_output(model, input_ids: torch.Tensor, layer: int, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Output of block ``layer`` for a [B, T] id batch, without gradient; the forward stops after that block."""
    got = {}

    def hook(m, a, o):
        got["h"] = _hidden(o).detach()
        raise _Stop

    handle = model.layers[layer].register_forward_hook(hook)
    try:
        with torch.no_grad():
            kw = {} if attention_mask is None else {"attention_mask": attention_mask}
            model.hf_model.get_decoder()(input_ids=input_ids, use_cache=False, **kw)
    except _Stop:
        pass
    finally:
        handle.remove()
    if "h" not in got:
        raise RuntimeError(f"block {layer} never ran")
    return got["h"]


def resume(model, layer: int, hidden: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Final-norm hidden states [B, T, d] resumed at block `layer + 1` by swapping blocks 0..`layer` for pass-throughs."""
    blocks = model.layers
    kept = [blocks[i] for i in range(layer + 1)]
    try:
        for i in range(layer + 1):
            blocks[i] = _PassThrough()
        kw = {} if attention_mask is None else {"attention_mask": attention_mask}
        return model.hf_model.get_decoder()(inputs_embeds=hidden, use_cache=False, **kw).last_hidden_state
    finally:
        for i, m in enumerate(kept):
            blocks[i] = m


@contextlib.contextmanager
def output_hooks(model, fns: dict[int, Callable[[torch.Tensor], torch.Tensor]]):
    """Forward hooks replacing block-l outputs by fns[l](output) (differentiable, every forward)."""
    with contextlib.ExitStack() as hooks:
        for layer, fn in fns.items():
            handle = model.layers[layer].register_forward_hook(lambda m, a, o, f=fn: _replace(o, f(_hidden(o))))
            hooks.callback(handle.remove)
        yield
