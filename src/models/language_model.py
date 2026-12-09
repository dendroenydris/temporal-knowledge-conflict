"""A causal language model behind one interface: chat tokenisation with spans, greedy generation and
complete-continuation scoring.

Every adapter (``src.models.adapters``) produces the same object; model differences are data on it
(stop tokens, chat-render settings, layer kinds), never branches in calling code.
"""
from __future__ import annotations

import contextlib
import copy
import gc
import logging
import math
from collections import Counter
from dataclasses import dataclass
from typing import Mapping, Sequence

import torch

ATTENTION = "attention"
LINEAR_ATTENTION = "linear_attention"
MAX_PREFILL_TOKENS = 32768  # padded prompt tokens per prefill when scoring is packed by rows
ROWS_PER_BATCH = 1024       # continuation rows per packed scoring batch
logger = logging.getLogger(__name__)

# Linear projections a LoRA adapter is attached to, by the block they sit in.
LORA_LEAVES = {
    "self_attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "linear_attn": ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"),
    "mlp": ("gate_proj", "up_proj", "down_proj"),
}


class UnsupportedOperation(RuntimeError):
    """The model's architecture does not support the requested operation."""


@dataclass(frozen=True)
class TokenizedPrompt:
    """A rendered chat prompt. ``spans`` maps a name to the half-open token range ``[start, end)``
    of that literal, or None when the literal was not given; ``query_last`` is the final token."""
    text: str
    input_ids: tuple[int, ...]
    spans: Mapping[str, tuple[int, int] | None]


@dataclass(frozen=True)
class Generation:
    text: str
    token_ids: tuple[int, ...]
    stopped: bool              # ended on a stop token; otherwise cut at max_new_tokens
    forbidden_token: bool      # emitted a token outside the model's text-only, non-thinking mode

    @property
    def truncated(self) -> bool:
        return not self.stopped

    @property
    def stop_reason(self) -> str:
        return "eos_or_eot" if self.stopped else "max_new_tokens"


@dataclass(frozen=True)
class ContinuationScore:
    """Log-probability of a continuation emitted directly after the prompt, end-of-turn included."""
    text: str
    token_ids: tuple[int, ...]
    token_logprobs: tuple[float, ...]

    @property
    def sum_logprob(self) -> float:
        return sum(self.token_logprobs)


class LanguageModel:
    """A loaded model with its tokenizer. Build it with ``src.models.load_model``."""

    def __init__(self, *, hf_model, tokenizer, layers, layer_kinds: Sequence[str], end_of_turn_id: int,
                 stop_token_ids: Sequence[int], system_message: str | None = None,
                 chat_template_kwargs: Mapping | None = None, forbidden_input_ids: Sequence[int] = (),
                 forbidden_generated_ids: Sequence[int] = (), name: str = "model", generation_cap: int | None = None,
                 raw_prompt: bool = False):
        if len(layer_kinds) != len(layers):
            raise ValueError("one layer kind per decoder layer")
        self.hf_model = hf_model
        self.tokenizer = tokenizer
        self.layers = layers
        self.layer_kinds = tuple(layer_kinds)
        self.end_of_turn_id = int(end_of_turn_id)
        self.stop_token_ids = frozenset(int(i) for i in stop_token_ids)
        self.system_message = system_message
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        self.forbidden_input_ids = frozenset(forbidden_input_ids)
        self.forbidden_generated_ids = frozenset(forbidden_generated_ids)
        self.name = name
        self.generation_cap = generation_cap
        self.raw_prompt = raw_prompt

    # ---- architecture ----

    @property
    def device(self) -> torch.device:
        return next(self.hf_model.parameters()).device

    @property
    def supports_edge_blocks(self) -> bool:
        """Every token mixer is softmax attention, so attention edges can be blocked through the mask."""
        return all(kind == ATTENTION for kind in self.layer_kinds)

    def require_edge_blocks(self) -> None:
        if not self.supports_edge_blocks:
            raise UnsupportedOperation(f"{self.name} has linear-attention layers; attention-edge blocking "
                                       "through the mask is not defined for them")

    def mixer(self, layer: int):
        """The token-mixer module (attention or linear attention) of a decoder layer."""
        block = self.layers[layer]
        return block.self_attn if self.layer_kinds[layer] == ATTENTION else block.linear_attn

    def lora_target_modules(self) -> list[str]:
        """Full module names of every projection that LoRA adapts, in module order."""
        layer_ids = {id(layer): i for i, layer in enumerate(self.layers)}
        names = []
        for name, module in self.hf_model.named_modules():
            parent, _, leaf = name.rpartition(".")
            grand, _, block = parent.rpartition(".")
            if leaf in LORA_LEAVES.get(block, ()) and isinstance(module, torch.nn.Linear):
                owner = self.hf_model.get_submodule(grand)
                if id(owner) in layer_ids:
                    names.append(name)
        return names

    # ---- tokenisation ----

    def render_chat(self, text: str) -> str:
        """The user turn plus generation prompt as text. ``system_message`` None means no system turn;
        "" is an explicit empty system turn."""
        return self.tokenizer.apply_chat_template(self._messages(text), tokenize=False, add_generation_prompt=True,
                                                  **self.chat_template_kwargs)

    def _messages(self, text: str) -> list[dict]:
        system = [] if self.system_message is None else [{"role": "system", "content": self.system_message}]
        return system + [{"role": "user", "content": text}]

    def render_prompt(self, text: str, *, raw: bool = False) -> str:
        return (self.tokenizer.bos_token or "") + text if raw or self.raw_prompt else self.render_chat(text)

    def tokenize(self, text: str, spans: Mapping[str, str | None] | None = None) -> TokenizedPrompt:
        """Render ``text`` as a user turn and map each named literal of ``spans`` to its token range.
        A literal must occur exactly once in ``text``."""
        rendered = self.render_prompt(text)
        encoded = self.tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
        input_ids = list(encoded["input_ids"])
        if not self.raw_prompt and input_ids != self._chat_ids(text):
            raise ValueError("chat template text and token paths disagree")
        if set(input_ids) & self.forbidden_input_ids:
            raise ValueError("prompt contains a token outside the model's text-only input")
        offset = rendered.find(text)
        if offset < 0:
            raise ValueError("rendered chat template does not contain the prompt text")
        token_spans = {name: _token_span(encoded["offset_mapping"], _literal_span(text, literal, offset))
                       for name, literal in (spans or {}).items()}
        token_spans["query_last"] = (len(input_ids) - 1, len(input_ids))
        return TokenizedPrompt(text, tuple(input_ids), token_spans)

    def _chat_ids(self, text: str) -> list[int]:
        ids = self.tokenizer.apply_chat_template(self._messages(text), tokenize=True, add_generation_prompt=True,
                                                 return_dict=False, **self.chat_template_kwargs)
        return list(ids)

    def continuation_ids(self, prompt_ids: Sequence[int], text: str) -> list[int]:
        """Token ids of ``text`` emitted directly after the prompt (no added space), plus end of turn."""
        prefix = self.tokenizer.decode(list(prompt_ids), skip_special_tokens=False)
        combined = list(self.tokenizer.encode(prefix + text, add_special_tokens=False))
        if combined[:len(prompt_ids)] != list(prompt_ids):
            raise ValueError("the continuation changed the tokenization of the prompt")
        continuation = combined[len(prompt_ids):]
        if not continuation:
            raise ValueError("empty continuation")
        return continuation + [self.end_of_turn_id]

    def answer_text(self, token_ids: Sequence[int]) -> str:
        """Decoded answer of generated ids, without a final stop token."""
        ids = list(token_ids)
        if ids and ids[-1] in self.stop_token_ids:
            ids = ids[:-1]
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    # ---- generation ----

    def new_tokens(self, max_new_tokens: int) -> int:
        """The tokens a decode may generate: ``max_new_tokens``, at most the model's generation cap."""
        return max_new_tokens if self.generation_cap is None else min(max_new_tokens, self.generation_cap)

    @torch.no_grad()
    def generate(self, prompts: Sequence[TokenizedPrompt | Sequence[int]], max_new_tokens: int, *,
                 batch_size: int = 1) -> list[Generation]:
        """Greedy decoding until a stop token or ``max_new_tokens``. Prompts are decoded ``batch_size`` at a
        time, left-padded with explicit position ids and a KV cache. In bfloat16 the batch composition can
        change results, so experiments fix ``batch_size`` and the prompt order."""
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        max_new_tokens = self.new_tokens(max_new_tokens)
        ids = [_ids(p) for p in prompts]
        out = []
        for begin in range(0, len(ids), batch_size):
            out += self._generate_batch(ids[begin:begin + batch_size], max_new_tokens)
        return out

    def _generate_batch(self, prompts: list[list[int]], max_new_tokens: int) -> list[Generation]:
        device, pad, rows = self.device, self.end_of_turn_id, len(prompts)
        feed, mask = self._left_padded(prompts)
        generated, done, past = [[] for _ in prompts], [False] * rows, None
        for _ in range(max_new_tokens):
            position_ids = (mask.cumsum(-1) - 1).clamp(min=0)[:, -feed.shape[1]:]
            outputs = self.hf_model(input_ids=feed, attention_mask=mask, position_ids=position_ids,
                                    past_key_values=past, use_cache=True, logits_to_keep=1)
            past = outputs.past_key_values
            for row, token_id in enumerate(outputs.logits[:, -1].argmax(-1).tolist()):
                if not done[row]:
                    generated[row].append(token_id)
                    done[row] = token_id in self.stop_token_ids
            if all(done):
                break
            feed = torch.tensor([[pad if done[r] else generated[r][-1]] for r in range(rows)],
                                dtype=torch.long, device=device)
            mask = torch.cat([mask, mask.new_ones(rows, 1)], 1)
        return [self._generation(token_ids, stopped) for token_ids, stopped in zip(generated, done)]

    def _left_padded(self, prompts: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        """Input ids left-padded with end of turn to the longest prompt, and the matching attention mask."""
        width, pad = max(map(len, prompts)), self.end_of_turn_id
        ids = torch.tensor([[pad] * (width - len(p)) + p for p in prompts], dtype=torch.long, device=self.device)
        mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], dtype=torch.long,
                            device=self.device)
        return ids, mask

    def _generation(self, token_ids: list[int], stopped: bool) -> Generation:
        content = token_ids[:-1] if stopped else token_ids
        return Generation(text=self.tokenizer.decode(content, skip_special_tokens=True), token_ids=tuple(token_ids),
                          stopped=stopped, forbidden_token=bool(set(token_ids) & self.forbidden_generated_ids))

    # ---- scoring ----

    def score_continuations(self, prompts: Sequence[TokenizedPrompt | Sequence[int]],
                            continuations: Sequence[Sequence[str]], *, chunk: int = 256,
                            rows_per_batch: int = ROWS_PER_BATCH,
                            max_prefill_tokens: int = MAX_PREFILL_TOKENS) -> list[list[ContinuationScore]]:
        """Teacher-forced log-probabilities of each prompt's continuations, as emitted by the model (the
        caller adds any answer tags) and followed by end of turn. Several prompts are prefilled together;
        their continuations are scored ``chunk`` rows at a time from copies of that cache.

        The prompts are ordered by length and consecutive ones packed until their continuation rows reach about
        ``rows_per_batch`` (``pack_by_rows``); each batch's rows are ordered by continuation length, and on CUDA
        out-of-memory the batch is re-packed with half the rows (one prompt: half the chunk) and retried."""
        if len(prompts) != len(continuations):
            raise ValueError("one list of continuations per prompt")
        ids = [_ids(p) for p in prompts]
        cont_ids = [[self.continuation_ids(p, text) for text in texts] for p, texts in zip(ids, continuations)]
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        packed = []
        retries = Counter()
        for begin, end in pack_by_rows([(len(ids[i]), len(cont_ids[i])) for i in order], rows_per_batch,
                                       max_prefill_tokens):
            part = order[begin:end]
            packed += self._terms_halving_on_oom([ids[i] for i in part], [cont_ids[i] for i in part], chunk,
                                                 max_prefill_tokens, retries)
        if retries:
            logger.warning("Scorer OOM: %d batch reductions: %s", sum(retries.values()), dict(retries))
        terms = [None] * len(ids)
        for i, t in zip(order, packed):
            terms[i] = t
        return [[_score(text, cont, row) for text, cont, row in zip(texts, conts, rows)]
                for texts, conts, rows in zip(continuations, cont_ids, terms)]

    def _terms_halving_on_oom(self, prompts, conts, chunk, max_prefill_tokens, retries):
        try:
            return self._prefix_cached_terms(prompts, conts, chunk)
        except RuntimeError as exc:
            if not _out_of_memory(exc):
                raise
        # Retry only after the except block: the exception's traceback holds the failed forward's frames and their
        # CUDA tensors, which are freed only once it is gone.
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if len(prompts) > 1:
            half = max(1, sum(map(len, conts)) // 2)
            retries[f"rows_per_batch={half}"] += 1
            return [t for begin, end in pack_by_rows([(len(p), len(c)) for p, c in zip(prompts, conts)], half,
                                                     max_prefill_tokens)
                    for t in self._terms_halving_on_oom(prompts[begin:end], conts[begin:end], chunk,
                                                        max_prefill_tokens, retries)]
        if chunk > 1:
            half = max(1, chunk // 2)
            retries[f"chunk={half}"] += 1
            return self._terms_halving_on_oom(prompts, conts, half, max_prefill_tokens, retries)
        raise torch.OutOfMemoryError("out of memory scoring a single prompt with a single continuation chunk")

    @torch.no_grad()
    def padded_terms(self, prompts: Sequence[Sequence[int]], continuations: Sequence[Sequence[int]], *, batch: int,
                     within=None, width: int | None = None, left_padded: bool = False) -> list[list[float]]:
        """log P of every token of each (prompt, continuation ids) job. ``batch`` jobs share one full forward of
        their prompt + continuation sequences, padded with end of turn under a 2D attention mask and without
        position ids (right-padded, or left-padded with ``left_padded``; to at least ``width`` positions when given:
        a fixed forward shape). within(job indices) -> a context manager entered around that forward (e.g. per-row
        patches)."""
        device, out = self.device, []
        for begin in range(0, len(prompts), batch):
            part = list(range(begin, min(begin + batch, len(prompts))))
            seqs = [list(prompts[i]) + list(continuations[i]) for i in part]
            ids, mask, offsets = self._padded(seqs, width, left_padded)
            with within(part) if within is not None else contextlib.nullcontext():
                logits = self.hf_model(input_ids=ids, attention_mask=mask, use_cache=False).logits
            for b, i in enumerate(part):
                n, z = offsets[b] + len(prompts[i]), list(continuations[i])
                lp = torch.log_softmax(logits[b, n - 1:n + len(z) - 1].float(), -1)
                terms = lp.gather(-1, torch.tensor(z, device=device)[:, None])[:, 0].cpu().tolist()
                if not all(math.isfinite(v) for v in terms):
                    raise ValueError("token log probabilities must be finite")
                out.append(terms)
        return out

    def _padded(self, seqs: list[list[int]], width: int | None, left: bool):
        """Ids padded with end of turn to the longest sequence (at least ``width``), the 2D mask, and each row's
        offset of its first real token."""
        T, pad = max(max(map(len, seqs)), width or 0), self.end_of_turn_id
        fill = [T - len(s) for s in seqs]
        rows = [[pad] * f + s if left else s + [pad] * f for s, f in zip(seqs, fill)]
        masks = [[0] * f + [1] * len(s) if left else [1] * len(s) + [0] * f for s, f in zip(seqs, fill)]
        as_tensor = lambda v: torch.tensor(v, dtype=torch.long, device=self.device)
        return as_tensor(rows), as_tensor(masks), fill if left else [0] * len(seqs)

    @torch.no_grad()
    def _prefix_cached_terms(self, prompts: list[list[int]], conts: list[list[list[int]]],
                             chunk: int) -> list[list[list[float]]]:
        device, pad = self.device, self.end_of_turn_id
        lengths = torch.tensor([len(p) for p in prompts], dtype=torch.long, device=device)
        ids, mask = self._left_padded(prompts)
        flat = sorted(((b, j, c) for b, cs in enumerate(conts) for j, c in enumerate(cs)), key=lambda row: len(row[2]))
        out = [[None] * len(cs) for cs in conts]
        prefill = self.hf_model(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(-1) - 1).clamp(min=0),
                                use_cache=True, logits_to_keep=1)
        first = torch.log_softmax(prefill.logits[:, -1].float(), dim=-1)
        for begin in range(0, len(flat), chunk):
            part = flat[begin:begin + chunk]
            rows_b = torch.tensor([b for b, _, _ in part], dtype=torch.long, device=device)
            heads = torch.tensor([c[0] for _, _, c in part], device=device)
            rows = [[v] for v in first[rows_b, heads].cpu().tolist()]
            tail = max(len(c) for _, _, c in part) - 1
            if tail > 0:
                # the last chunk takes the prefill cache itself: nothing reads it afterwards
                last = begin + chunk >= len(flat)
                cache = prefill.past_key_values if last else copy.deepcopy(prefill.past_key_values)
                cache.reorder_cache(rows_b)
                feed = torch.tensor([c[:-1] + [pad] * (tail + 1 - len(c)) for _, _, c in part], dtype=torch.long, device=device)
                target = torch.tensor([c[1:] + [0] * (tail + 1 - len(c)) for _, _, c in part], dtype=torch.long, device=device)
                attention = torch.cat([mask[rows_b], mask.new_ones(len(part), tail)], 1)
                positions = lengths[rows_b, None] + torch.arange(tail, device=device)
                logits = self.hf_model(input_ids=feed, attention_mask=attention, position_ids=positions,
                                       past_key_values=cache, use_cache=True).logits
                picked = _target_logprobs(logits, target)
                del cache, logits
                for row, (_, _, c), values in zip(rows, part, picked):
                    row += values[:len(c) - 1]
            for (b, j, _), row in zip(part, rows):
                out[b][j] = row
        return out


def pack_by_rows(shapes: Sequence[tuple[int, int]], rows_per_batch: int,
                 max_prefill_tokens: int = MAX_PREFILL_TOKENS) -> list[tuple[int, int]]:
    """Consecutive (prompt tokens, continuation rows) shapes -> ``[begin, end)`` ranges whose continuation rows
    total about ``rows_per_batch``. A range closes before a prompt that would exceed the row target or make the
    padded prefill (prompts x longest prompt) larger than ``max_prefill_tokens``; every range holds at least one
    prompt, so a prompt with more rows than the target stands alone."""
    if type(rows_per_batch) is not int or rows_per_batch < 1:
        raise ValueError("rows_per_batch must be a positive integer")
    ranges, begin, rows, longest = [], 0, 0, 0
    for i, (tokens, n_rows) in enumerate(shapes):
        if i > begin and (rows + n_rows > rows_per_batch or (i - begin + 1) * max(longest, tokens) > max_prefill_tokens):
            ranges.append((begin, i))
            begin, rows, longest = i, 0, 0
        rows += n_rows
        longest = max(longest, tokens)
    if shapes:
        ranges.append((begin, len(shapes)))
    return ranges


def _out_of_memory(exc: BaseException) -> bool:
    return isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower()


def _target_logprobs(logits: torch.Tensor, target: torch.Tensor) -> list[list[float]]:
    """Log-probability of each target token, one row at a time: log_softmax is row-wise, so the values equal
    those of the whole batch, without a float copy of every row's full-vocabulary logits."""
    return [torch.log_softmax(row.float(), dim=-1).gather(-1, t[:, None])[:, 0].cpu().tolist()
            for row, t in zip(logits, target)]


def _ids(prompt: TokenizedPrompt | Sequence[int]) -> list[int]:
    return list(prompt.input_ids if isinstance(prompt, TokenizedPrompt) else prompt)


def _score(text: str, token_ids: list[int], logprobs: list[float]) -> ContinuationScore:
    if not all(math.isfinite(v) for v in logprobs):
        raise ValueError("token log probabilities must be finite")
    return ContinuationScore(text, tuple(token_ids), tuple(logprobs))


def _literal_span(text: str, literal: str | None, offset: int) -> tuple[int, int] | None:
    if literal is None:
        return None
    literal = str(literal)
    start = text.find(literal)
    if start < 0 or text.find(literal, start + 1) >= 0:
        raise ValueError(f"span literal must occur exactly once in the prompt: {literal!r}")
    return offset + start, offset + start + len(literal)


def _token_span(offsets, char_span: tuple[int, int] | None) -> tuple[int, int] | None:
    if char_span is None:
        return None
    hits = [i for i, (start, end) in enumerate(offsets) if end > char_span[0] and start < char_span[1]]
    if not hits:
        raise ValueError("span literal covers no token")
    return hits[0], hits[-1] + 1
