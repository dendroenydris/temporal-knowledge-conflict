"""Per-(row, layer, query head) attention interventions (`edge`, `ko`, `z`) on eager softmax attention."""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from contextlib import ExitStack

import numpy as np
import torch

from src.models import ATTENTION
from src.utils.hashing import seeded_int

RECEIVERS = ("RG", "FG")


def attention_layers(model) -> dict:
    return {i: model.mixer(i) for i, kind in enumerate(model.layer_kinds) if kind == ATTENTION}


def _gqa_ratio(model) -> int:
    cfg = model.hf_model.config
    cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    return cfg.num_attention_heads // cfg.num_key_value_heads


class HeadEdits:
    """Context manager over one prompt geometry (Y, F) for per-row head edits (`edge`/`ko`/`z`) and recording."""

    def __init__(self, model, Y, F):
        self.model, self.Y, self.F, self.maxY = model, list(Y), int(F), max(Y)
        self.groups = _gqa_ratio(model)
        attn = attention_layers(model)
        if not attn:
            raise ValueError("head edits need softmax-attention layers")
        self.mod = sys.modules[type(next(iter(attn.values()))).__module__]
        if not hasattr(self.mod, "eager_attention_forward"):
            raise RuntimeError(f"{self.mod.__name__} has no eager_attention_forward")
        if getattr(model.hf_model.config, "_attn_implementation", "eager") != "eager":
            raise RuntimeError("head edits need eager attention")
        self.compiled, self.recording, self.calls = None, None, 0
        self.z_applied, self.q0 = defaultdict(int), {}

    def __enter__(self):
        with ExitStack() as hooks:
            self.orig = self.mod.eager_attention_forward
            self.mod.eager_attention_forward = self._wrapper
            hooks.callback(setattr, self.mod, "eager_attention_forward", self.orig)
            for l, attn in attention_layers(self.model).items():
                handle = attn.o_proj.register_forward_pre_hook(lambda m, a, l=l: self._z_pre(l, a))
                hooks.callback(handle.remove)
            self._hooks = hooks.pop_all()
        return self

    def __exit__(self, *exc):
        self._hooks.close()

    def layout(self, rows, repeat: int = 1, with_z: bool = True) -> dict:
        """Per-layer tensors for the rows (row b becomes rows b*repeat .. b*repeat+repeat-1 when repeat > 1)."""
        rec, zs = defaultdict(list), defaultdict(list)
        for b, op in enumerate(rows):
            if not op:
                continue
            seen = set()
            for l, h, recv, K, V in op.get("edge", ()):
                if recv not in RECEIVERS:
                    raise ValueError(recv)
                if (l, h) in seen:
                    raise ValueError(f"row {b}: two recompute edits on layer {l} head {h}")
                seen.add((l, h)); rec[l].append((b, h, recv, K, V, ()))
            for l, h, keys in op.get("ko", ()):
                if (l, h) in seen:
                    raise ValueError(f"row {b}: two recompute edits on layer {l} head {h}")
                if not keys or max(keys) > self.maxY:
                    raise ValueError("ko keys must be non-empty and precede the receivers")
                seen.add((l, h)); rec[l].append((b, h, "RG", None, None, tuple(keys)))
            if with_z:
                zseen = set()
                for z in op.get("z", ()):
                    l, h, pos, vec = z[:4]
                    mode = z[4] if len(z) > 4 else "set"
                    if (l, h) in zseen:
                        raise ValueError(f"row {b}: two z edits on layer {l} head {h}")
                    if min(pos) <= self.maxY:
                        raise ValueError("z positions must follow the year span")
                    zseen.add((l, h)); zs[l].append((b, h, tuple(pos), vec, mode, op.get("observe")))
        invalid = (set(rec) | set(zs)) - set(attention_layers(self.model))
        if invalid:
            raise ValueError(f"head edits need softmax-attention layers: {sorted(invalid)}")
        out = {}
        for l, items in rec.items():
            b = torch.tensor([x[0] for x in items]); hh = torch.tensor([x[1] for x in items])
            fg = torch.tensor([x[2] == "FG" for x in items])
            sub = [i for i, x in enumerate(items) if x[3] is not None]
            K = torch.stack([items[i][3] for i in sub]) if sub else None
            V = torch.stack([items[i][4] for i in sub]) if sub else None
            ko = [(i, k) for i, x in enumerate(items) for k in x[5]]
            if repeat > 1:
                r = torch.arange(repeat)
                b = (b[:, None] * repeat + r).flatten(); hh = hh.repeat_interleave(repeat); fg = fg.repeat_interleave(repeat)
                sub = [i * repeat + k for i in sub for k in range(repeat)]
                K = K.repeat_interleave(repeat, 0) if K is not None else None
                V = V.repeat_interleave(repeat, 0) if V is not None else None
                ko = [(i * repeat + k, key) for i, key in ko for k in range(repeat)]
            out[l] = {"b": b, "h": hh, "fg": fg, "sub": torch.tensor(sub, dtype=torch.long), "K": K, "V": V,
                      "ko": (torch.tensor([i for i, _ in ko], dtype=torch.long), torch.tensor([k for _, k in ko], dtype=torch.long))}
        zout = {}
        for l, items in zs.items():
            groups = defaultdict(list)
            for b, h, pos, vec, mode, observe in items:
                groups[(pos, mode)].append((b, h, vec, observe))
            zout[l] = [{"pos": torch.tensor(pos), "mode": mode, "b": torch.tensor([x[0] for x in g]),
                        "h": torch.tensor([x[1] for x in g]), "vec": torch.stack([x[2] for x in g]),
                        "ids": [(x[0], l, x[1]) for x in g], "observe": [x[3] for x in g]} for (pos, mode), g in groups.items()]
        return {"rec": out, "z": zout}

    def expected_z(self, rows) -> set:
        return {(b, z[0], z[1]) for b, op in enumerate(rows) if op for z in op.get("z", ())}

    def check_z_once(self, rows):
        want = self.expected_z(rows)
        if set(self.z_applied) != want or any(v != 1 for v in self.z_applied.values()):
            raise AssertionError(f"z edits must be applied exactly once per row: {dict(self.z_applied)} vs {sorted(want)}")

    def _wrapper(self, module, query, key, value, attention_mask, *args, **kwargs):
        out, w = self.orig(module, query, key, value, attention_mask, *args, **kwargs)
        self.calls += 1
        l = module.layer_idx
        B, H, q, d = query.shape
        kv = key.shape[-2]
        if out.shape != (B, q, H, d):
            raise RuntimeError(f"unexpected eager attention output shape {tuple(out.shape)}")
        q0 = kv - q
        self.q0[l] = q0
        if self.recording is not None:
            if q0 != 0:
                raise RuntimeError("recording needs a plain full forward")
            self.recording["K"][l] = key[0][:, self.Y].detach().clone()
            self.recording["V"][l] = value[0][:, self.Y].detach().clone()
        r = None if self.compiled is None else self.compiled["rec"].get(l)
        if r is None:
            return out, w
        dev = query.device
        b, hh = r["b"].to(dev), r["h"].to(dev)
        g = hh // self.groups
        qs = query[b, hh]
        ks, vs = key[b, g].clone(), value[b, g].clone()
        if len(r["sub"]):
            si = r["sub"].to(dev); Yt = torch.tensor(self.Y, device=dev)
            ks[si[:, None], Yt[None, :]] = r["K"].to(dev, ks.dtype)
            vs[si[:, None], Yt[None, :]] = r["V"].to(dev, vs.dtype)
        scaling = kwargs.get("scaling", args[0] if args else module.scaling)
        sc = torch.matmul(qs, ks.transpose(1, 2)) * scaling
        if attention_mask is not None:
            m = attention_mask[:, 0, :, :kv]
            sc = sc + (m[b] if m.shape[0] == B else m[0].expand_as(sc))
        else:
            qp = torch.arange(q0, kv, device=dev)[:, None]; kp = torch.arange(kv, device=dev)[None, :]
            sc = sc.masked_fill((kp > qp)[None], float("-inf"))
        qpos = torch.arange(q0, kv, device=dev)
        recv = torch.where(r["fg"].to(dev)[:, None], qpos[None, :] >= self.F, qpos[None, :] > self.maxY)
        ki, kk = r["ko"]
        if len(ki):
            kom = torch.zeros(len(b), kv, dtype=torch.bool, device=dev)
            kom[ki.to(dev), kk.to(dev)] = True
            sc = sc.masked_fill(kom[:, None, :] & recv[:, :, None], float("-inf"))
        p = torch.softmax(sc, dim=-1, dtype=torch.float32).to(query.dtype)
        o = torch.matmul(p, vs)
        out = out.clone()
        out[b, :, hh] = torch.where(recv[..., None], o, out[b, :, hh])
        return out, w

    def _z_pre(self, l, args):
        # some attention modules gate before o_proj: z reads and replaces the actual o_proj input, after any gate
        x = args[0]
        B, q, _ = x.shape
        H = attention_layers(self.model)[l].config.num_attention_heads
        out = x.reshape(B, q, H, -1)
        if self.recording is not None:
            self.recording["Z"][l] = out[0][self.recording["P"]].transpose(0, 1).detach().clone()
        for zg in (() if self.compiled is None else self.compiled["z"].get(l, ())):
            pos = zg["pos"].to(x.device) - self.q0[l]
            if pos.min() < 0 or pos.max() >= q:
                continue
            before = out
            out = out.clone()
            b, hh = zg["b"].to(x.device), zg["h"].to(x.device)
            vec = zg["vec"].to(x.device, out.dtype)
            bi, pi = b[:, None].expand(-1, len(pos)), pos[None, :].expand(len(b), -1)
            hi = hh[:, None].expand(-1, len(pos))
            out[bi, pi, hi] = vec if zg["mode"] == "set" else out[bi, pi, hi] + vec
            for k in zg["ids"]:
                self.z_applied[k] += 1
            for i, observe in enumerate(zg["observe"]):
                if observe is not None:
                    row, head = int(b[i]), int(hh[i])
                    observe(l, head, before[row, pos, head], out[row, pos, head])
        return (out.reshape_as(x), *args[1:])


def record_heads(model, prompt, Y, P) -> dict:
    """Clean per-layer post-RoPE K/V at Y and head outputs at P (float32; None on non-softmax layers)."""
    from src.interventions.hooks import device_of
    eng = HeadEdits(model, Y, max(P))
    eng.recording = {"K": {}, "V": {}, "Z": {}, "P": list(P)}
    with torch.no_grad(), eng:
        model.hf_model(input_ids=torch.tensor([list(prompt)], device=device_of(model)), use_cache=False)
    rec, attn = eng.recording, attention_layers(model)
    if set(rec["K"]) != set(attn) or set(rec["Z"]) != set(attn):
        raise RuntimeError("attention not routed through eager_attention_forward")
    return {k: [rec[k][l].float() if l in rec[k] else None for l in range(len(model.layers))] for k in ("K", "V", "Z")}


def layer_matched_draws(S, n_heads: int, n: int, key: str, tag: str = "") -> list[list[tuple[int, int]]]:
    """n disjoint head sets matching S's per-layer head counts, seeded by sha256(key|draw|tag|j)."""
    by = Counter(l for l, _ in S)
    inS = set(map(tuple, S))
    out = []
    for j in range(n):
        seed = seeded_int(key, "draw", tag, j, digits=12)
        rng = np.random.default_rng(seed)
        D = []
        for l in sorted(by):
            pool = [h for h in range(n_heads) if (l, h) not in inS]
            if len(pool) < by[l]:
                raise ValueError(f"layer {l}: no disjoint layer-matched draw of {by[l]} heads")
            D += [(l, int(x)) for x in sorted(rng.choice(pool, by[l], replace=False))]
        out.append(D)
    return out
