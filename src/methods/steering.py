"""Add or scale a direction in the residual stream."""
from __future__ import annotations

import torch

from src.methods.patching import coords, working_float


def add(h, vector):
    x = working_float(h)
    return (x + vector.to(h.device, x.dtype)).to(h.dtype)


def scaled_write(h, direction, lam):
    return (h.float() + lam * direction).to(h.dtype)


def project(v: torch.Tensor, B: torch.Tensor, part: str) -> torch.Tensor:
    """The part of v in the row space of B ("in") or orthogonal to it ("out")."""
    c = coords(v, B)
    p = c @ B.to(c.device, c.dtype)
    return p if part == "in" else v.float() - p
