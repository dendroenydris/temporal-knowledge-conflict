"""Intervened execution: candidate scoring and greedy generation for rows of equal-length prompts, each row with
its own patches, attention-edge blocks and head edits, on the model's own KV / recurrent cache.

Per row batch the prompt is prefilled with the patches (applied there exactly once; later positions read them
through the cache), every continuation is scored teacher-forced from a copy of that cache, and greedy decoding
continues from the cache itself. Edge blocks and head edits act on every forward (prefill, scoring, decoding). Rows
never see each other (no padding), so each row equals its own single-row run up to float rounding.

The defaults fix the forward shapes, which decide the rounding in bfloat16: the whole prompt is prefilled per row
batch, every forward gets an explicit 4D causal mask on all-softmax models, and continuations are scored row by
row (all of a row's continuations in one forward, padded to the longest of the batch, `score_chunk` rows per
forward), summed in float32 in token order. Faster layouts are opt-in: `prefix` prefills the shared prompt prefix
once per call, `score_chunk=None` packs (row, continuation) pairs up to the element bound. Edge blocks need the
explicit mask; models with linear-attention layers run without one. The prefill and the decoding steps compute the
logits of the last fed position only, and decoding continues only the rows with new tokens to generate.
"""
from __future__ import annotations

import contextlib
import copy
from dataclasses import dataclass
from typing import Callable, Sequence

import torch

from src.interventions.edges import Blocking, EdgeBlock, causal_mask, sliding_window
from src.interventions.heads import HeadEdits
from src.interventions.hooks import Patch, Patching, device_of, dtype_of

SCORE_ELEMENTS = 1 << 27  # bound on (candidate rows x continuation positions x vocabulary) per scoring forward


@dataclass
class Row:
    """One execution row. prompt / continuations / max_new override the call's shared values.
    prefix_kv: (source prompt, positions, "k" | "v" | "kv"): after the shared prefix prefill, the row's cached keys
    and/or values at those prefix positions (every layer, every KV head) are replaced by the source prompt's."""
    patches: Sequence[Patch] = ()
    edges: Sequence[EdgeBlock] = ()
    heads: dict | None = None
    prompt: Sequence[int] | None = None
    continuations: Sequence[Sequence[int]] | None = None
    max_new: int | None = None
    prefix_kv: tuple | None = None
    score: bool = True


@dataclass
class RowResult:
    tokens: list[int]
    done: bool
    scores: list[float] | None
    token_logprobs: list[list[float]] | None = None


def _earliest(row: Row, T: int, head_year) -> int:
    first = [min(p.positions) for p in row.patches]
    first += [b.queries.first(T) for b in row.edges]
    if row.heads:
        first.append(max(head_year) + 1)
    return min(first, default=T)


def run(model, rows: Sequence[Row], *, pad_id: int | None = None, prompt: Sequence[int] | None = None,
        continuations: Sequence[Sequence[int]] = (), max_new: int = 0, stop_ids: Sequence[int] = (),
        stop_text: Callable[[list[int]], bool] | None = None, prefix: int | None = 0,
        explicit_mask: bool | None = None, head_year=None, batch: int = 192, score_chunk: int | None = 64,
        token_logprobs: bool = False, last_logprobs: list | None = None) -> list[RowResult]:
    """Run rows; returns one RowResult per row (scores: summed continuation log-probs, None for rows with
    score=False). stop_text(tokens) ends a row as done. head_year: the year positions the rows' head edits refer to.
    prefix: length of the prompt prefix prefilled once per call (0: none; None: up to the earliest intervened
    position). explicit_mask: None means on exactly when every mixer is softmax attention.
    last_logprobs (a list) receives the float32 log-softmax [n, V] at the last prompt position of each row batch.
    pad_id: the model's end-of-turn id unless given."""
    if not rows:
        return []
    pad_id = model.end_of_turn_id if pad_id is None else pad_id
    prompts = [list(r.prompt if r.prompt is not None else prompt) for r in rows]
    T = len(prompts[0])
    if any(len(p) != T for p in prompts):
        raise ValueError("rows of one call must share the prompt length")
    conts = [list(r.continuations if r.continuations is not None else continuations) for r in rows]
    caps = [model.new_tokens(max_new if r.max_new is None else r.max_new) for r in rows]
    if explicit_mask is None:
        explicit_mask = model.supports_edge_blocks
    if any(r.edges for r in rows):
        model.require_edge_blocks()
        if not explicit_mask:
            raise ValueError("edge blocks need the explicit mask")
    with_heads = any(r.heads for r in rows)
    if with_heads and head_year is None:
        raise ValueError("head edits need head_year")
    earliest = min(_earliest(r, T, head_year) for r in rows)
    if prefix is None:
        prefix = min(earliest, T - 1)
    if not 0 <= prefix <= min(earliest, T - 1):
        raise ValueError(f"prefix {prefix} must precede every intervened position ({earliest}) and the final token")
    if any(r.prefix_kv for r in rows):
        for r in rows:
            if r.prefix_kv and (not 0 < prefix or r.prefix_kv[2] not in ("k", "v", "kv")
                                or not r.prefix_kv[1] or max(r.prefix_kv[1]) >= prefix or min(r.prefix_kv[1]) < 0):
                raise ValueError(f"prefix_kv: parts k|v|kv and positions inside [0, {prefix})")

    model_hf, dev, dtype = model.hf_model, device_of(model), dtype_of(model)
    window = sliding_window(model) if explicit_mask else None
    mask = (lambda n, q, kv: causal_mask(n, q, kv, dev, dtype, window=window)) if explicit_mask else (lambda n, q, kv: None)
    stop_ids = set(stop_ids)

    def forward(ids, cache, n, q, kv, keep_last):
        kw = {"logits_to_keep": 1} if keep_last else {}
        m = mask(n, q, kv)
        if m is not None:
            kw["attention_mask"] = m
        return model_hf(input_ids=ids, past_key_values=cache, use_cache=True, **kw)

    heads_of = {}
    pre = None
    if prefix:
        for p in prompts:
            heads_of.setdefault(tuple(p[:prefix]), len(heads_of))
        for r in rows:
            if r.prefix_kv:
                heads_of.setdefault(tuple(r.prefix_kv[0][:prefix]), len(heads_of))
        with torch.no_grad():
            pre = forward(torch.tensor([list(h) for h in heads_of], device=dev), None, len(heads_of), prefix, prefix,
                          True).past_key_values

    engine = HeadEdits(model, head_year, T - 1) if with_heads else contextlib.nullcontext()
    out = []
    with engine:
        for s0 in range(0, len(rows), batch):
            part = list(range(s0, min(s0 + batch, len(rows))))
            out += _run_batch(model, forward, rows, part, prompts, conts, caps, pre, heads_of, prefix, T, pad_id,
                              stop_ids, stop_text, engine if with_heads else None, token_logprobs, last_logprobs,
                              score_chunk)
    if with_heads and engine.calls == 0:
        raise RuntimeError("attention never routed through eager_attention_forward: head edits would be no-ops")
    return out


@contextlib.contextmanager
def _contexts(model, rows, part, T, heads, *, prefill: bool, offset: int = 0):
    """Hook contexts for the batch rows `part` (indices into rows) of one forward."""
    with contextlib.ExitStack() as stack:
        if any(rows[i].edges for i in part):
            stack.enter_context(Blocking(model, [rows[i].edges for i in part], T))
        if heads is not None:
            heads.compiled = heads.layout([rows[i].heads for i in part], with_z=prefill)
        patching = None
        if prefill and any(rows[i].patches for i in part):
            patching = stack.enter_context(Patching(model, [rows[i].patches for i in part], offset))
        yield patching


def _run_batch(model, forward, rows, part, prompts, conts, caps, pre, heads_of, prefix, T, pad_id, stop_ids,
               stop_text, heads, want_tokens, last_logprobs, score_chunk):
    dev = device_of(model)
    n = len(part)
    cache = None
    if pre is not None:
        cache = copy.deepcopy(pre)
        cache.reorder_cache(torch.tensor([heads_of[tuple(prompts[i][:prefix])] for i in part], dtype=torch.long, device=dev))
        for b, i in enumerate(part):
            if rows[i].prefix_kv:
                src, positions, parts = rows[i].prefix_kv
                h = heads_of[tuple(src[:prefix])]
                Pk = torch.tensor(sorted(set(positions)), device=dev)
                for layer, origin in zip(cache.layers, pre.layers):
                    if layer.keys.shape[-2] != prefix:
                        raise ValueError("prefix_kv needs a full (non-sliding) prefix cache")
                    if "k" in parts:
                        layer.keys[b, :, Pk] = origin.keys[h, :, Pk]
                    if "v" in parts:
                        layer.values[b, :, Pk] = origin.values[h, :, Pk]
    if heads is not None:
        heads.z_applied.clear()
    with torch.no_grad(), _contexts(model, rows, part, T, heads, prefill=True, offset=prefix) as patching:
        o = forward(torch.tensor([prompts[i][prefix:] for i in part], device=dev), cache, n, T - prefix, T, True)
    if patching is not None:
        patching.check_once()
    if heads is not None:
        heads.check_z_once([rows[i].heads for i in part])
    cache = o.past_key_values
    last = o.logits[:, -1].float()
    first = torch.log_softmax(last, -1)
    if last_logprobs is not None:
        last_logprobs.append(first)

    scored = [rows[i].score for i in part]
    per_token = [[[float(first[b, c[0]])] for c in conts[i]] if scored[b] else None for b, i in enumerate(part)]
    totals = [[float(first[b, c[0]]) for c in conts[i]] if scored[b] else None for b, i in enumerate(part)]
    for chunk, Lc in _score_chunks(model, [conts[i] if scored[b] else [] for b, i in enumerate(part)], score_chunk):
        cs = [conts[part[b]][k] for b, k in chunk]
        tok = torch.tensor([[c[j] if j < len(c) else pad_id for j in range(1, Lc)] for c in cs], device=dev)
        live = torch.tensor([[j < len(c) for j in range(1, Lc)] for c in cs], device=dev)
        feed = torch.tensor([[c[j] if j < len(c) else pad_id for j in range(Lc - 1)] for c in cs], device=dev)
        c2 = copy.deepcopy(cache)
        c2.reorder_cache(torch.tensor([b for b, _ in chunk], dtype=torch.long, device=dev))
        with torch.no_grad(), _contexts(model, rows, [part[b] for b, _ in chunk], T, heads, prefill=False):
            logits = forward(feed, c2, len(chunk), Lc - 1, T + Lc - 1, False).logits
        lp = torch.stack([torch.log_softmax(logits[:, j].float(), -1).gather(-1, tok[:, j, None])[:, 0]
                          for j in range(Lc - 1)], 1)  # one position at a time: float32 is [rows, vocabulary]
        lp = torch.where(live, lp, 0.0)
        acc = first[torch.tensor([b for b, _ in chunk], device=dev), torch.tensor([c[0] for c in cs], device=dev)]
        for j in range(Lc - 1):  # float32, in token order
            acc = acc + lp[:, j]
        for (b, k), row_lp, total, c in zip(chunk, lp.tolist(), acc.tolist(), cs):
            per_token[b][k] += row_lp[:len(c) - 1]
            totals[b][k] = total
        del c2, logits, lp

    toks, done = [[] for _ in part], [False] * n
    cp = [caps[i] for i in part]
    live = [b for b in range(n) if cp[b] > 0]
    if live and len(live) < n:
        cache.reorder_cache(torch.tensor(live, dtype=torch.long, device=dev))
    halt = [cp[b] <= 0 for b in live]
    cap = max((cp[b] for b in live), default=0)
    nxt = last[live].argmax(-1) if live else None
    with torch.no_grad(), _contexts(model, rows, [part[b] for b in live], T, heads, prefill=False):
        for step in range(cap):
            for k, t in enumerate(nxt.tolist()):
                b = live[k]
                if not halt[k]:
                    toks[b].append(t)
                    done[b] = t in stop_ids or (stop_text is not None and stop_text(toks[b]))
                    halt[k] = done[b] or len(toks[b]) >= cp[b]
            if all(halt) or step == cap - 1:
                break
            feed = torch.tensor([[pad_id if halt[k] else toks[b][-1]] for k, b in enumerate(live)], device=dev)
            o = forward(feed, cache, len(live), 1, T + step + 1, True)
            nxt = o.logits[:, -1].argmax(-1)
    if heads is not None:
        heads.compiled = None
    return [RowResult(toks[b], done[b], totals[b], per_token[b] if want_tokens else None) for b in range(n)]


def memory_score_chunk(model, prompt_len: int, n_continuations: int, continuation_len: int, budget_bytes: int) -> int:
    """Rows per scoring forward (`run`'s score_chunk) whose repeated KV cache (rows x continuations x (prompt +
    continuation) tokens) plus float32 logits fit `budget_bytes`."""
    cfg = model.hf_model.config
    cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    kv_bytes = (2 * cfg.num_hidden_layers * cfg.num_key_value_heads * head_dim
                * next(model.hf_model.parameters()).element_size())
    per_row = n_continuations * ((prompt_len + continuation_len) * kv_bytes
                                 + max(1, continuation_len - 1) * cfg.vocab_size * 8)
    return max(1, int(budget_bytes // per_row))


def _score_chunks(model, conts, score_chunk):
    """(pairs, padded length) per scoring forward; pairs are (batch row, continuation). conts[b]: row b's
    continuations (empty for unscored rows); nothing is fed when no continuation has a second token. Every forward is
    padded to the longest continuation of the row batch."""
    Lc = max((len(c) for cs in conts for c in cs), default=0)
    if Lc <= 1:
        return []
    V = model.hf_model.get_output_embeddings().weight.shape[0]
    tails = [[(b, k) for k, c in enumerate(cs) if len(c) > 1] for b, cs in enumerate(conts)]
    scored = [ix for ix in tails if ix]
    if score_chunk is not None:
        return [([pair for ix in scored[s:s + score_chunk] for pair in ix], Lc)
                for s in range(0, len(scored), score_chunk)]
    pairs = [pair for ix in scored for pair in ix]
    step = max(1, SCORE_ELEMENTS // ((Lc - 1) * V))
    return [(pairs[s:s + step], Lc) for s in range(0, len(pairs), step)]
