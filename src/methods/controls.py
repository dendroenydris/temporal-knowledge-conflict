"""Controls matched by frame width, write dose or per-position norm."""
from __future__ import annotations

import math
from dataclasses import replace
from functools import lru_cache, partial
from typing import TYPE_CHECKING

import torch

from src.methods.patching import coords, interchange, patches, recorded, write_record
from src.methods.steering import add, project, scaled_write
from src.utils.hashing import seeded_int

if TYPE_CHECKING:
    from src.study.arms import Arm

MEASURED = ("dose", "dose_by_layer", "in_frame", "random_add")
MAX_ATTEMPTS, TOLERANCE, EXTREME_LOW, EXTREME_HIGH = 32, 0.01, 0.1, 10.0


def seeded_gaussian(shape, seed, *, dtype=torch.float32):
    """Draw on the CPU so the same seed gives the same values on every device."""
    return torch.randn(shape, generator=torch.Generator(device="cpu").manual_seed(int(seed)), dtype=dtype)


def random_basis(width, rank, seed, layer):
    """Seeded random rank-r frame per (width, layer, rank, seed): QR of a Gaussian d x r with sign-fixed R diagonal."""
    return _random_basis(width, rank, seed, layer).clone()


@lru_cache(maxsize=32)
def _random_basis(width, rank, seed, layer):
    key = int(seed) * 1_000_003 + int(layer) * 1_009 + int(rank)
    q, r = torch.linalg.qr(seeded_gaussian((width, rank), key, dtype=torch.float64), mode="reduced")
    sign = r.diagonal().sign()
    q = q * sign.masked_fill(sign == 0, 1)
    return q.T.float().contiguous()


@lru_cache(maxsize=32)
def _random_basis_on_device(width, rank, seed, layer, device):
    # Control patches only read these frames, so all units can share the device copy.
    return _random_basis(width, rank, seed, layer).to(device)


def gaussian_like(ref, seed):
    """Seeded Gaussian [|P|, d] scaled to ||ref_p|| per position."""
    z = seeded_gaussian(ref.shape, seed).to(ref.device)
    return z * (ref.float().norm(dim=-1, keepdim=True) / z.norm(dim=-1, keepdim=True).clamp_min(1e-12))


def complement_basis(frame, seed):
    """A random frame of the same width, in the orthogonal complement."""
    w, d = frame.shape
    g = seeded_gaussian((d, w), seed).to(frame.device)
    for _ in range(2):
        g = g - frame.T @ (frame @ g)
    return torch.linalg.qr(g, mode="reduced").Q.T


def gaussian_dose(h, seed, *, total=None, per_position=None, basis=None):
    """Calibrate a seeded Gaussian write to a layer or to individual positions."""
    shape = h.shape if basis is None else (len(h), len(basis))
    direction = seeded_gaussian(shape, seed).to(h.device)
    if basis is not None:
        direction = direction @ basis.to(h.device)
    if per_position is None:
        return calibrate(h, direction, total)[1]
    return torch.cat([calibrate(x, d, t)[1]
                      for x, d, t in zip(h.split(1), direction.split(1), per_position)])


def total_l2(records) -> float:
    """Total L2 over the layers of one row's write records."""
    return math.sqrt(sum(r["total_l2"] ** 2 for r in records))


def _proposal(h, source, B):
    x, s, Bw = h.float(), source.to(h.device).float(), B.to(h.device).float()
    return ((s - x) @ Bw.T) @ Bw


def calibrate(h, d, target):
    """(lambda, patched states, info) with ||cast(h + lambda d) - h|| matched to target (total over positions)."""
    info = {"target": float(target), "attempts": 0, "unmatchable": False, "extreme": False, "rel_error": None}
    if target == 0.0:
        info.update(lam=0.0, rel_error=0.0, zero="zero target: strict zero")
        return 0.0, h.clone(), info
    n0 = float(d.norm())
    if n0 == 0.0 or not math.isfinite(n0):
        info.update(lam=None, unmatchable=True, zero="zero random proposal with a nonzero target: unmatchable")
        return None, h.clone(), info

    def cast_l2(lam):
        out = scaled_write(h, d, lam)
        return float((out.float() - h.float()).norm()), out

    lo, hi, lam, best = 0.0, None, target / n0, None
    for k in range(MAX_ATTEMPTS):
        got, out = cast_l2(lam)
        info["attempts"] = k + 1
        err = abs(got - target) / target
        if best is None or err < best[0]:
            best = (err, lam, out)
        if err <= TOLERANCE:
            break
        if got < target:
            lo = lam
            lam = lam * 2 if hi is None else (lam + hi) / 2
        else:
            hi = lam
            lam = (lo + lam) / 2
    err, lam, out = best
    info.update(lam=lam, rel_error=err, extreme=bool(lam > EXTREME_HIGH or lam < EXTREME_LOW), unmatched=err > TOLERANCE)
    return lam, out, info


def next_joint_lambda(target, history):
    """Next lambda for a joint control matched along its own trajectory."""
    if target == 0.0:
        return 0.0
    l1, t1 = history[-1]
    if len(history) >= 2:
        l0, t0 = history[-2]
        if t1 != t0:
            return max(0.0, l1 + (target - t1) * (l1 - l0) / (t1 - t0))
    return l1 * target / t1 if t1 > 0 else l1 * 2


def joint_match(target, history) -> dict:
    """The attempt of a joint control closest to its target: lambda, achieved total and matching flags."""
    lam, got = min(history, key=lambda x: abs(x[1] - target))
    err = abs(got - target) / target if target else 0.0
    return {"target": target, "lam": lam, "achieved": got, "rel_error": err, "attempts": len(history),
            "unmatched": err > TOLERANCE, "extreme": bool(lam > EXTREME_HIGH or lam < EXTREME_LOW) if target else False,
            "unmatchable": target > 0 and got == 0.0}


def joint(arm: Arm) -> bool:
    """A write on several layers: its measured controls share one lambda."""
    layers = arm.params.get("bases") or arm.params.get("vectors") or arm.params.get("sources") or {}
    return len(layers) > 1 and arm.control_kind not in ("random_add", "dose_by_layer")


def gaussian_in(B: torch.Tensor, n: int, seed: int) -> torch.Tensor:
    return seeded_gaussian((n, B.shape[0]), int(seed) % (2 ** 63)) @ B.float().cpu()


def matched(arm: Arm, kind: str, seed: int, *, name: str | None = None) -> Arm:
    """The control of `kind` of an interchange or add arm."""
    p, pos = arm.params, arm.params["positions"]
    sd = lambda l: seeded_int(arm.name, kind, seed, l, digits=12)

    def rand(l, B):
        device = B.device if arm.op == "interchange" and kind in ("width", "dose", "dose_by_layer") else "cpu"
        return _random_basis_on_device(int(B.shape[1]), int(B.shape[0]), seed, l, device)

    def proposal(l):
        if arm.op == "interchange":
            B, s = p["bases"][l], p["sources"][l]
            if kind in ("dose", "dose_by_layer"):
                return lambda h: _proposal(h, s, rand(l, B))
            g = gaussian_in(B, s.shape[0], sd(l))
            return lambda h: g * (coords(s.to(h.device) - h, B).norm(dim=-1, keepdim=True).cpu()
                                  / g.norm(dim=-1, keepdim=True).clamp_min(1e-12)) if joint(arm) else g
        v, B = p["vectors"][l], (p["bases"] or {}).get(l)
        part = p["part"]
        if kind in ("dose", "dose_by_layer"):
            Br = rand(l, B) if B is not None else random_basis(v.shape[-1], 1, seed, l)
            d = project(v, Br, "in" if part in ("in", "full") else "out")
        else:
            g = gaussian_like(v, sd(l))
            d = project(g, B, part) if B is not None and part != "full" else g
        return lambda h: d

    def build(rec, measured=None):
        if kind in ("random_add", "dose_by_layer"):
            norms = {r["layer"]: r["total_l2"] for r in measured["records"]}
            if kind == "dose_by_layer":
                return patches({l: _dosed(proposal(l), n, rec, l) for l, n in norms.items()}, pos), ()
            fns = {}
            for l, B in p["bases"].items():
                direction = gaussian_in(rand(l, B), len(pos), sd(l))
                fns[l] = _dosed(lambda h, d=direction: d, norms[l], rec, l)
            return patches(fns, pos), ()
        if kind in ("width", "norm"):
            if arm.op == "interchange":
                fns = {l: recorded(partial(interchange, source=p["sources"][l], B=rand(l, B)), rec,
                                   source=p["sources"][l], width=int(B.shape[0]), layer=l) for l, B in p["bases"].items()}
            else:
                fns = {l: recorded(partial(add, vector=gaussian_like(v, sd(l))), rec, layer=l) for l, v in p["vectors"].items()}
            return patches(fns, pos), ()
        layers = sorted((p.get("bases") if arm.op == "interchange" else p["vectors"]).keys())
        if "lam" in measured:
            fns = {l: _scaled(proposal(l), measured["lam"], rec, l) for l in layers}
        else:
            l, = layers
            fns = {l: _dosed(proposal(l), total_l2(measured["records"]), rec, l)}
        return patches(fns, pos), ()
    background = arm.params.get("background", ())
    full = build
    if background:
        def full(rec, measured=None):
            got = build(rec, measured)
            extra = [b.build([], None) for b in background]
            return got[0] + [x for e in extra for x in e[0]], got[1] + tuple(x for e in extra for x in e[1])
    return replace(arm, name=name or f"{arm.name}~{kind}", role="control", build=full, control_of=arm.name,
                   control_kind=kind, seed=seed, columns={**arm.columns, "seed": seed})


def _dosed(direction, target, rec, layer):
    def f(h):
        lam, out, info = calibrate(h, direction(h).to(h.device).float(), target)
        rec.append({**write_record(h, out, layer=layer, reason=info.get("zero"))})
        return out
    return f


def _scaled(direction, lam, rec, layer):
    def f(h):
        out = scaled_write(h, direction(h).to(h.device).float(), lam)
        rec.append(write_record(h, out, layer=layer))
        return out
    return f


def dose_random(baseline, source, unit, *parts) -> list:
    """Add a seeded Gaussian step with the per-position norm of source minus baseline."""
    import numpy as np
    rng = np.random.default_rng(seeded_int("item6-dose-random", unit, *parts, digits=15))
    out = []
    for b, s in zip(baseline, source):
        b_np, s_np = b.detach().float().cpu().numpy(), s.detach().float().cpu().numpy()
        direction = rng.normal(size=s_np.shape).astype(b_np.dtype)
        norm = np.linalg.norm(direction, axis=-1, keepdims=True)
        step = direction / np.where(norm > 0, norm, 1.0) * np.linalg.norm(s_np - b_np, axis=-1, keepdims=True)
        out.append(torch.from_numpy(b_np + step).to(device=b.device, dtype=b.dtype))
    return out
