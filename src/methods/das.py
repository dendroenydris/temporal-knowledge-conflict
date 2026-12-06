"""Fit and save Boundless DAS or fixed-rank DAS frames at residual-stream or head-write sites."""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from src.interventions.hooks import block_output, device_of, output_hooks, resume


def continuation_logprobs(model, hidden, prompts, conts, hits: list | None = None, *,
                          all_positions: bool = False) -> torch.Tensor:
    """Summed log P(cont | prompt) per row from final hidden states [B, T, d] of right-padded prompt + cont sequences."""
    dev = hidden.device
    rows = torch.tensor([b for b, c in enumerate(conts) for _ in c], device=dev)
    pos = torch.tensor([len(p) - 1 + j for p, c in zip(prompts, conts) for j in range(len(c))], device=dev)
    tok = torch.tensor([t for c in conts for t in c], device=dev)
    head = model.hf_model.get_output_embeddings()
    logits = head(hidden)[rows, pos] if all_positions else head(hidden[rows, pos])
    lp = torch.log_softmax(logits.float(), -1)
    tl = lp[torch.arange(len(tok), device=dev), tok]
    out = torch.zeros(len(conts), device=dev, dtype=tl.dtype).index_add(0, rows, tl)
    if hits is not None:
        ok = (lp.argmax(-1) == tok).float()
        n = torch.zeros(len(conts), device=dev).index_add(0, rows, torch.ones_like(ok))
        hits += (torch.zeros(len(conts), device=dev).index_add(0, rows, ok) == n).tolist()
    return out

FLOOR, FLOOR_RUN = 1e-3, 64
CHECKPOINTS = (256, 384, 512, 640)   # of 768 updates; scaled for other lengths


@dataclass(frozen=True)
class FitSpec:
    method: str = "boundless"        # boundless | das
    updates: int = 768
    batch: int = 32
    seed: int = 103
    rank: int | None = None          # das
    lr: float = 0.01                 # das
    rotation_lr: float = 1e-3
    boundary_lr: float = 1e-2
    warmup: float = 0.1
    t_start: float = 50.0
    t_end: float = 0.1
    penalty: float = 1.0
    init_boundary: float = 0.5
    orthogonal_map: str = "matrix_exp"


def orth_columns(M, tol=1e-6):
    """Orthonormal basis U [d, k] of the column span of M [d, m] (singular values > tol x max)."""
    M = torch.as_tensor(M, dtype=torch.float64)
    if M.numel() == 0 or M.shape[1] == 0:
        return M.new_zeros(M.shape[0], 0)
    u, s, _ = torch.linalg.svd(M, full_matrices=False)
    return u[:, s > tol * s.max().clamp_min(1e-300)]


def head_span(heads, head_dim):
    """Orthonormal basis [d, <= |heads| x head_dim] of the o_proj columns of the given heads."""
    return orth_columns(torch.cat([w[:, h * head_dim:(h + 1) * head_dim].double() for w, h in heads], 1))


def hidden_size(model) -> int:
    cfg = model.hf_model.config
    return (cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg).hidden_size


def layer_seed(seed: int, layer: int, n_layers: int) -> int:
    """The fit seed for one layer; seed x 100 + layer in a fit over several layers."""
    return int(seed) if n_layers == 1 else int(seed) * 100 + int(layer)


class _Weight(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.weight = nn.Parameter(w)


class Boundless(nn.Module):
    def __init__(self, k, seed, spec: FitSpec, device):
        super().__init__()
        w = torch.empty(k, k, device=device)
        torch.nn.init.orthogonal_(w, generator=torch.Generator(device=device).manual_seed(seed))
        self.rot = torch.nn.utils.parametrizations.orthogonal(_Weight(w), orthogonal_map=spec.orthogonal_map,
                                                              use_trivialization=True)
        self.b = nn.Parameter(torch.tensor([float(spec.init_boundary)], device=device))
        self.k, self.t, self.R = k, spec.t_start, None

    def cache(self, detach):
        self.R = self.rot.weight.detach() if detach else self.rot.weight

    def width(self) -> int:
        return max(0, min(self.k, math.ceil(float(torch.clamp(self.b, FLOOR, 1.0) * self.k))))

    def op(self, h, s, hard):
        R = self.R if self.R is not None else self.rot.weight
        idx = torch.arange(self.k, device=h.device, dtype=torch.float32)
        if hard:
            m = (idx < self.width()).float()
        else:
            right = torch.clamp(self.b, FLOOR, 1.0) * self.k
            m = torch.sigmoid(idx / self.t) * torch.sigmoid((right - idx) / self.t)
        return (h.float() + torch.matmul(m * torch.matmul((s - h).float(), R), R.T)).to(h.dtype)

    def basis(self):
        return self.rot.weight.detach()[:, :self.width()].T

    def penalty(self):
        return self.b.sum()


def interchange_projected(h, s, basis):
    return (h.float() + ((s - h).float() @ basis.T) @ basis).to(h.dtype)


class Fixed(nn.Module):
    def __init__(self, k, rank, seed, device):
        super().__init__()
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        self.raw = nn.Parameter(torch.linalg.qr(torch.randn(k, rank, generator=g), mode="reduced")[0].to(device))

    def cache(self, detach):
        pass

    def basis(self):
        return torch.linalg.qr(self.raw.float(), mode="reduced")[0].T

    def op(self, h, s, hard):
        B = self.basis()
        return interchange_projected(h, s, B)

    def penalty(self):
        return torch.zeros((), device=self.raw.device)


class Frames(nn.Module):
    """One frame per layer; spans[l] (U [d, k]) restricts the layer's frame to U^T h."""

    def __init__(self, d, layers, spec: FitSpec, spans=None, device=None):
        super().__init__()
        self.layers, self.spec, self.d = sorted(int(l) for l in layers), spec, d
        self.frames = nn.ModuleDict()
        for l in self.layers:
            U = (spans or {}).get(l)
            k, sd = (d if U is None else int(U.shape[1])), layer_seed(spec.seed, l, len(self.layers))
            self.frames[str(l)] = Boundless(k, sd, spec, device) if spec.method == "boundless" else Fixed(k, spec.rank, sd, device)
            self.register_buffer(f"span_{l}", None if U is None else U.detach().float().to(device))

    def span(self, l):
        return getattr(self, f"span_{l}")

    def ops(self, hard=False) -> dict:
        def op(l, h, s):
            f, U = self.frames[str(l)], self.span(l)
            if U is None:
                return f.op(h, s.to(h.device), hard)
            x, y = h.float() @ U, s.to(h.device).float() @ U
            return (h.float() + (f.op(x, y, hard) - x) @ U.T).to(h.dtype)
        return {l: (lambda h, s, l=l: op(l, h, s)) for l in self.layers}

    def set_temperature(self, t):
        """The annealed temperature, scaled by k / d for a frame in a k-dim span."""
        for l in self.layers:
            U = self.span(l)
            self.frames[str(l)].t = t if U is None else t * U.shape[1] / self.d

    def cache(self, detach):
        for f in self.frames.values():
            f.cache(detach)

    def penalty(self):
        return torch.stack([f.penalty().reshape(()) for f in self.frames.values()]).mean()

    @torch.no_grad()
    def bases(self) -> dict:
        """{layer: hard row basis [w, d] in residual coordinates}."""
        out = {}
        for l in self.layers:
            B, U = self.frames[str(l)].basis().float(), self.span(l)
            out[l] = (B @ U.T if U is not None else B).contiguous().cpu()
        return out

    def widths(self) -> dict:
        return {l: int(B.shape[0]) for l, B in self.bases().items()}


def _pad(seqs, pad, device):
    T = max(map(len, seqs))
    return torch.tensor([list(s) + [pad] * (T - len(s)) for s in seqs], device=device)


def _at(h, R, src, op):
    rows = torch.arange(h.shape[0], device=h.device)[:, None]
    out = h.clone()
    out[rows, R] = op(h[rows, R], src)
    return out


def interchange_logprob(model, ops, prompts, conts, positions, sources, pad, *, hits=None) -> torch.Tensor:
    """Per-row summed log P(cont | prompt) with ops[l](states at positions, sources[l]) applied at every layer of ops
    (truncated forward from the first layer)."""
    dev = device_of(model)
    layers = sorted(ops)
    H = block_output(model, _pad([list(p) + list(c) for p, c in zip(prompts, conts)], pad, dev), layers[0])
    R = torch.as_tensor(positions, device=dev)
    Hp = _at(H, R, sources[layers[0]].to(dev, H.dtype), ops[layers[0]])
    live = {l: (lambda h, l=l: _at(h, R, sources[l].to(dev, h.dtype), ops[l])) for l in layers[1:]}
    with output_hooks(model, live):
        hs = resume(model, layers[0], Hp)
    return continuation_logprobs(model, hs, prompts, conts, hits)


def checkpoints(updates: int) -> tuple:
    return tuple(sorted({max(1, round(c * updates / 768)) for c in CHECKPOINTS}))


def _conditions(c, late):
    hi = c["lift_ci"][1] if c.get("lift_ci") else None
    met = []
    if c.get("ce_ratio") is not None and c["ce_ratio"] >= 0.95 and c.get("lift") is not None and c["lift"] <= 0.02:
        met.append("b")
    if (c.get("floor") and hi is not None and hi < 0.05) or (late and c.get("all_in")):
        met.append("c")
    return met


def fit(model, layers, batches, spec: FitSpec, *, pad, spans=None, check=None):
    """Fit frames jointly, with optional development futility stops. Returns (bases, log)."""
    dev = device_of(model)
    d = hidden_size(model)
    F = Frames(d, layers, spec, spans, dev)
    if spec.method == "boundless":
        opt = torch.optim.Adam([{"params": [p for f in F.frames.values() for p in f.rot.parameters()], "lr": spec.rotation_lr},
                                {"params": [f.b for f in F.frames.values()], "lr": spec.boundary_lr}])
        W = int(spec.warmup * spec.updates)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda u: u / max(1, W) if u < W else max(0.0, (spec.updates - u) / max(1, spec.updates - W)))
        temps = torch.linspace(spec.t_start, spec.t_end, spec.updates).tolist()
    else:
        opt, sched, temps = torch.optim.Adam(F.parameters(), lr=spec.lr), None, None
    log = {"spec": asdict(spec), "loss": [], "hit": [], "checks": [], "status": "completed", "stopped_at": None}
    at = checkpoints(spec.updates) if check else ()
    ce0 = check(F, with_lift=False)["ce_dev"] if check else None
    floor_run = {l: 0 for l in F.layers}
    t0 = time.perf_counter()
    for u in range(spec.updates):
        bt = batches(u)
        if temps:
            F.set_temperature(temps[u])
        F.cache(detach=False)
        hits = []
        lp = interchange_logprob(model, F.ops(), bt["prompts"], bt["conts"], bt["positions"], bt["sources"], pad, hits=hits)
        if spec.method == "boundless":
            loss = -lp.sum() / sum(map(len, bt["conts"])) + spec.penalty * F.penalty()
        else:
            loss = -lp.mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at update {u}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if sched:
            sched.step()
        F.cache(detach=True)
        log["loss"].append(float(loss.detach().cpu()))
        log["hit"].append(sum(hits) / max(1, len(hits)))
        if spec.method == "boundless":
            for l in F.layers:
                floor_run[l] = floor_run[l] + 1 if float(F.frames[str(l)].b.detach()) < FLOOR else 0
        if u + 1 in at:
            c = check(F)
            c.update(update=u + 1, ce_ratio=c["ce_dev"] / ce0 if ce0 else None,
                     floor=all(v >= FLOOR_RUN for v in floor_run.values()),
                     all_in=all(w == (d if F.span(l) is None else F.span(l).shape[1]) for l, w in c["widths"].items()))
            c["conditions"] = _conditions(c, u + 1 >= at[min(2, len(at) - 1)])
            log["checks"].append(c)
            if len(log["checks"]) > 1 and set(c["conditions"]) & set(log["checks"][-2]["conditions"]):
                log.update(status="stopped_futile", stopped_at=u + 1)
                break
    log["seconds"] = time.perf_counter() - t0
    return F.bases(), log


def save(directory: Path, fid: str, bases: dict, meta: dict) -> None:
    """<fid>.pt then <fid>.json, each written atomically: a frame is complete once its .json exists."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    meta = json.loads(json.dumps(meta, default=str))
    torch.save({"bases": {str(l): b.float().cpu() for l, b in bases.items()}, "meta": meta}, directory / f"{fid}.pt.tmp")
    os.replace(directory / f"{fid}.pt.tmp", directory / f"{fid}.pt")
    (directory / f"{fid}.json.tmp").write_text(json.dumps(meta))
    os.replace(directory / f"{fid}.json.tmp", directory / f"{fid}.json")


def load(directory, fid: str, *, frozen=False) -> tuple[dict | None, str | None]:
    """({layer: basis [w, d]}, None), or (None, why the frame is unavailable)."""
    p = Path(directory) / f"{fid}.pt"
    if not (p.exists() and p.with_suffix(".json").exists()):
        return None, f"frame {fid} not available"
    meta = json.loads(p.with_suffix(".json").read_text())
    if meta.get("fit_status", meta.get("status", "completed")) != "completed":
        return None, f"fit stopped as futile at update {meta.get('stopped_at') or meta.get('stopped_at_update')}"
    z = torch.load(p, map_location="cpu", weights_only=False)
    bases = {int(l): B.float() for l, B in z["bases"].items()}
    if frozen and (meta.get("id") != fid or z.get("meta", {}).get("id") != fid
                   or {int(l): m["width"] for l, m in meta["layers"].items()} != {l: len(B) for l, B in bases.items()}):
        return None, f"frame {fid} has inconsistent JSON and tensor metadata"
    return bases, None
