"""LoRA training on record schedules, with resumable fits and saved adapters."""
from __future__ import annotations

import functools
import math
import os
import random
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import torch

from src.utils.formats import dumps, read_jsonl, write_jsonl

Example = tuple[list[int], list[int]]  # (prompt ids, answer ids ending in end-of-turn[, answer labels])
MAX_EXAMPLE_TOKENS = 512


@dataclass
class LoraRecipe:
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.0
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    learning_rate: float = 3e-4
    weight_decay: float = 0.0
    update_size: int = 4
    max_grad_norm: float = 1.0
    warmup_updates: int = 0
    warmup_from_zero: bool = False
    microbatch_size: int = 1
    padded_length: int = 0
    padding_side: str = "right"
    loss_in_float32: bool = False
    bf16_autocast: bool = False
    adapters_in_base_dtype: bool = False

    @classmethod
    def from_config(cls, values: Mapping) -> "LoraRecipe":
        values = dict(values)
        if "target_modules" in values:
            values["target_modules"] = tuple(values["target_modules"])
        return cls(**values)


CUBLAS_WORKSPACE = ":4096:8"


@contextmanager
def deterministic_kernels():
    """Use deterministic kernels and restore torch settings on exit."""
    # cuBLAS reads this at its first handle creation, so leave it set after exit.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE)
    cudnn = torch.backends.cudnn
    previous = (torch.are_deterministic_algorithms_enabled(), torch.backends.cuda.matmul.allow_tf32,
                cudnn.allow_tf32, cudnn.benchmark)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = cudnn.allow_tf32 = cudnn.benchmark = False
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous[0])
        torch.backends.cuda.matmul.allow_tf32, cudnn.allow_tf32, cudnn.benchmark = previous[1:]


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def lora_targets(lm, recipe: LoraRecipe) -> list[str]:
    """The model's adaptable projections whose leaf name is in the recipe's target modules."""
    targets = sorted(name for name in lm.lora_target_modules() if name.rsplit(".", 1)[-1] in recipe.target_modules)
    if not targets:
        raise ValueError("no LoRA targets for this recipe")
    return targets


def attach_lora(lm, recipe: LoraRecipe, *, seed: int):
    """Freeze the base weights and attach freshly seeded LoRA weights."""
    from peft import LoraConfig, get_peft_model
    targets, hf_model = lora_targets(lm, recipe), lm.hf_model
    hf_model.requires_grad_(False)
    seed_everything(seed)
    model = get_peft_model(hf_model, LoraConfig(r=recipe.rank, lora_alpha=recipe.alpha, lora_dropout=recipe.dropout,
                                                target_modules=list(targets), bias="none", task_type="CAUSAL_LM"),
                           autocast_adapter_dtype=not recipe.adapters_in_base_dtype)
    if recipe.adapters_in_base_dtype:
        _draw_in_place(model, seed)
    model.eval()
    return model


def _draw_in_place(model, seed: int) -> None:
    """Replay the two linear initialisations before the LoRA draw in the base dtype."""
    from peft.tuners.lora import LoraLayer
    seed_everything(seed)
    with torch.no_grad():
        for _, layer in model.named_modules():
            if isinstance(layer, LoraLayer):
                a, b = layer.lora_A["default"].weight, layer.lora_B["default"].weight
                for weight in (a, b):
                    torch.nn.init.kaiming_uniform_(torch.empty_like(weight), a=math.sqrt(5))
                torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5))
                b.zero_()


def detach_lora(model):
    """Remove the LoRA layers and return the unchanged base model."""
    return model.unload()


@contextmanager
def adapter_scan(lm, recipe: LoraRecipe, *, seed: int):
    """Yield a loader for successive saved adapters on one inference-only LoRA model."""
    model = attach_lora(lm, recipe, seed=seed)

    def load(path):
        put_adapter(model, path)
        return model

    try:
        model.requires_grad_(False)
        yield load
    finally:
        detach_lora(model)


@contextmanager
def adapter_cut(model, off_from: int | None):
    """The LoRA update is zero at every position in blocks off_from.. (None: no cut)."""
    import re
    pattern = re.compile(r"\.layers\.(\d+)\..*lora_B\.default$")
    handles = []
    if off_from is not None:
        for name, module in model.named_modules():
            m = pattern.search(name)
            if m and int(m.group(1)) >= off_from:
                handles.append(module.register_forward_hook(lambda _m, _a, o: o * 0))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def adapter_state(model) -> dict[str, torch.Tensor]:
    from peft import get_peft_model_state_dict
    return {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}


def load_adapter_state(model, state: Mapping[str, torch.Tensor]) -> None:
    from peft import set_peft_model_state_dict
    set_peft_model_state_dict(model, state)
    actual = adapter_state(model)
    if set(actual) != set(state) or any(not torch.equal(actual[k], state[k]) for k in state):
        raise ValueError("adapter state was not restored exactly")


def encode_examples(lm, records) -> dict[str, Example]:
    """record_id -> (chat prompt ids of the question, answer ids as emitted after the prompt + end of turn)."""
    examples = {}
    for record in records:
        if record["record_id"] in examples:
            raise ValueError(f"duplicate record id {record['record_id']}")
        prompt = list(lm.tokenize(record["question"]).input_ids)
        answer = list(lm.continuation_ids(prompt, record["answer"]))
        if not answer or len(prompt) + len(answer) > MAX_EXAMPLE_TOKENS:
            raise ValueError("empty or oversized training example")
        examples[record["record_id"]] = (prompt, answer)
    return examples


def _capture_rng() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _restore_rng(state: Mapping) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def _record_loss(model, prompt, answer, update_size: int, device, labels=None):
    """Mean loss over the answer tokens; `labels`: per answer token the target, -100 to leave a token out."""
    ids = torch.tensor([prompt + answer], device=device)
    labels = torch.tensor([[-100] * len(prompt) + list(answer if labels is None else labels)], device=device)
    return model(input_ids=ids, labels=labels, use_cache=False).loss / update_size


def _microbatch_loss(model, part: Sequence[Example], supervised: int, recipe: LoraRecipe, device):
    """Summed answer-token loss of the part over the update's supervised (answer) tokens."""
    width = recipe.padded_length or max(len(p) + len(a) for p, a in part)
    if any(len(p) + len(a) > width for p, a in part):
        raise ValueError("record longer than the padded length")
    if recipe.padding_side == "left":
        pad = lambda row, value: [value] * (width - len(row)) + row
    else:
        pad = lambda row, value: row + [value] * (width - len(row))
    ids = torch.tensor([pad(p + a, a[-1]) for p, a in part], device=device)
    mask = torch.tensor([pad([1] * (len(p) + len(a)), 0) for p, a in part], device=device)
    labels = torch.tensor([pad([-100] * len(p) + a, -100) for p, a in part], device=device)
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=recipe.bf16_autocast)
    with autocast:
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    if recipe.loss_in_float32:
        logits = logits.float()
    total = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1),
                                              ignore_index=-100, reduction="sum")
    return total / float(supervised)


def _update(model, optimizer, batch: Sequence[Example], recipe: LoraRecipe, parameters) -> float:
    optimizer.zero_grad(set_to_none=True)
    device = next(iter(parameters)).device
    supervised = sum(len(example[1]) for example in batch)
    losses = []
    for start in range(0, len(batch), recipe.microbatch_size):
        part = batch[start:start + recipe.microbatch_size]
        loss = _record_loss(model, *part[0][:2], len(batch), device, *part[0][2:]) if recipe.microbatch_size == 1 else \
            _microbatch_loss(model, part, supervised, recipe, device)
        loss.backward()
        losses.append(loss.detach().reshape(()))
    values = torch.stack(losses).tolist()
    if not all(math.isfinite(v) for v in values):
        raise ValueError("non-finite training loss")
    if any(p.grad is None for p in parameters):
        raise ValueError("missing adapter gradient")
    norm = torch.nn.utils.clip_grad_norm_(parameters, recipe.max_grad_norm)
    if not math.isfinite(float(norm)) and any(not torch.isfinite(p.grad).all() for p in parameters):
        raise ValueError("non-finite adapter gradient")
    optimizer.step()
    total = 0.0
    for v in values:
        total += v
    return total


@dataclass
class FitState:
    """Everything a fit needs to resume exactly after `cursor` updates."""
    cursor: int
    adapter: dict
    optimizer: dict
    rng: dict = field(repr=False)


def fit_lora(model, examples: Mapping[str, Example], sequence: Sequence[str], recipe: LoraRecipe, *,
             seed: int, start_state: Mapping[str, torch.Tensor], resume: FitState | None = None,
             on_update: Callable[[int, float, Callable[[], FitState]], None] | None = None) -> list[float]:
    """Return losses for the updates run, passing a resumable snapshot factory to `on_update`."""
    if len(sequence) % recipe.update_size:
        raise ValueError("schedule must consist of complete updates")
    load_adapter_state(model, start_state)
    seed_everything(seed)
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters:
        raise ValueError("no trainable adapter parameters")
    optimizer = torch.optim.AdamW(parameters, lr=recipe.learning_rate, weight_decay=recipe.weight_decay)
    cursor = 0
    if resume is not None:
        load_adapter_state(model, resume.adapter)
        optimizer.load_state_dict(resume.optimizer)
        _restore_rng(resume.rng)
        cursor = resume.cursor

    def snapshot(update):
        return lambda: FitState(update, adapter_state(model), {k: _clone(v) for k, v in optimizer.state_dict().items()},
                                _capture_rng())

    losses = []
    with deterministic_kernels():
        for update in range(cursor, len(sequence) // recipe.update_size):
            keys = sequence[update * recipe.update_size:(update + 1) * recipe.update_size]
            if recipe.warmup_updates:
                done = update if recipe.warmup_from_zero else update + 1
                for group in optimizer.param_groups:
                    group["lr"] = recipe.learning_rate * min(1.0, done / recipe.warmup_updates)
            loss = _update(model, optimizer, [examples[k] for k in keys], recipe, parameters)
            losses.append(loss)
            if on_update is not None:
                on_update(update + 1, loss, snapshot(update + 1))
    return losses


def _clone(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _clone(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone(v) for v in value]
    return value


def continuation(finished: FitState) -> FitState:
    """Carry a finished fit's weights, optimizer and RNG into a new schedule."""
    return FitState(0, finished.adapter, finished.optimizer, finished.rng)


def load_adapter_file(path: Path) -> dict:
    """An adapter state saved as adapter.pt (torch) or adapter.safetensors."""
    if Path(path).suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(path))
    return torch.load(path, map_location="cpu", weights_only=True)


def put_adapter(model, adapter) -> None:
    """Restore a state dict or a saved adapter on the attached model."""
    load_adapter_state(model, load_adapter_file(adapter) if isinstance(adapter, (str, Path)) else adapter)


def checkpointed_fit(arm_dir: Path, model, examples, sequence, recipe, *, seed: int, start_state,
                     checkpoint_every: int, snapshots: tuple[int, ...] = (), resume_from: Path | None = None,
                     continue_from: Path | None = None) -> dict:
    """Resume a fit or start from a prefix (`resume_from`) or another schedule (`continue_from`)."""
    if (arm_dir / "adapter.pt").exists():
        return load_adapter_file(arm_dir / "adapter.pt")
    checkpoint = arm_dir / "checkpoint.pt"
    source = checkpoint if checkpoint.exists() else resume_from
    resume = FitState(**torch.load(source, map_location="cpu", weights_only=False)) if source else None
    if resume is None and continue_from is not None:
        resume = continuation(FitState(**torch.load(continue_from, map_location="cpu", weights_only=False)))
        start_state = resume.adapter
    trace = arm_dir / "training.jsonl"
    first = resume.cursor if resume else 0
    write_jsonl(trace, [r for r in read_jsonl(trace, missing_ok=True) if r["update"] <= first])
    total = len(sequence) // recipe.update_size
    with trace.open("a") as stream:
        def on_update(update, loss, snapshot):
            stream.write(dumps({"update": update, "loss": loss}) + "\n")
            stream.flush()
            if update in snapshots:
                (arm_dir / f"k{update}").mkdir(parents=True, exist_ok=True)
                torch.save(adapter_state(model), arm_dir / f"k{update}/adapter.pt")
            if update % checkpoint_every == 0 or update == total:
                torch.save(vars(snapshot()), checkpoint)
        fit_lora(model, examples, sequence, recipe, seed=seed, start_state=start_state, resume=resume, on_update=on_update)
    state = adapter_state(model)
    torch.save(state, arm_dir / "adapter.pt")
    return state


def deterministic(stage):
    """Run a stage that loads, trains or evaluates a model with deterministic kernels (set before loading)."""
    @functools.wraps(stage)
    def run(cfg, out):
        with deterministic_kernels():
            return stage(cfg, out)
    return run


_LOADED: dict[str, object] = {}


def language_model(model_cfg):
    """The model `model_cfg` describes, loaded once per process for consecutive stages."""
    import json
    from omegaconf import OmegaConf
    from src.models import load_model
    key = json.dumps(OmegaConf.to_container(OmegaConf.create(model_cfg), resolve=True), sort_keys=True)
    if key not in _LOADED:
        _LOADED.clear()
        _LOADED[key] = load_model(model_cfg)
    return _LOADED[key]


def run_blocks(spec) -> list[int]:
    """The blocks a run trains, evaluates and analyses: the first `limit_blocks` of `blocks`, all when unset."""
    blocks = list(spec.blocks)
    return blocks[:spec.limit_blocks] if spec.get("limit_blocks") else blocks


def locate(out: Path, saved, relative: str) -> Path:
    """The file in this run's output, else in the saved directory `saved` (may be None)."""
    for root in [out] + ([Path(saved)] if saved else []):
        if (root / relative).exists():
            return root / relative
    raise FileNotFoundError(relative)
