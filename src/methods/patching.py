"""Activation interchange, full-state replacement and write recording."""
from __future__ import annotations

import torch

from src.interventions import Patch


def working_float(x):
    return x.to(torch.float64 if x.dtype == torch.float64 else torch.float32)


def coords(h, B):
    """Frame coordinates h B^T [.., r] (float32, float64 for float64 input)."""
    x = working_float(h)
    return x @ B.to(x.device, x.dtype).T


def interchange(h, source, B):
    x = working_float(h)
    Bw = B.to(x.device, x.dtype)
    return (x + ((source.to(x.device, x.dtype) - x) @ Bw.T) @ Bw).to(h.dtype)


def set_state(h, source):
    return source.to(h.device, h.dtype)


def write_norms(h, out) -> dict:
    """Actual post-cast write of one patched row: total and per-position L2."""
    per = (out.float() - h.float()).norm(dim=-1)
    return {"total_l2": float(per.square().sum().sqrt()), "pos_l2": [float(x) for x in per]}


def write_record(h, out, *, source=None, width=None, layer=None, reason=None) -> dict:
    """Record of one actual write: dtype, total and per-position L2, frame width, source norm, layer, why it is zero."""
    return {"hook": "block_output_post", "dtype": str(h.dtype).replace("torch.", ""), **write_norms(h, out), "width": width,
            "source_norm": None if source is None else float(source.float().norm()), "zero_reason": reason, "layer": layer}


def recorded(fn, record: list, *, source=None, width=None, layer=None):
    """fn that appends its actual post-cast write to record on every call."""
    def g(h):
        out = fn(h)
        r = write_record(h, out, source=source, width=width, layer=layer)
        if r["total_l2"] == 0.0:
            r["zero_reason"] = "identical source and target in the frame" if source is not None else "no write"
        record.append(r)
        return out
    return g


def patches(fns: dict, positions) -> list:
    """One map patch per layer at the positions (a single positions list, or {layer: positions})."""
    pos = lambda l: positions[l] if isinstance(positions, dict) else positions
    return [Patch(l, pos(l), fn, "map") for l, fn in sorted(fns.items())]
