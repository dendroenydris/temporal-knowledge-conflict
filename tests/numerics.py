"""Score tolerances of the equality tests across forward layouts (cached vs full recompute, prefix vs none, batch and
chunk sizes, write-backs of a model's own states).

On CPU every model runs the plain torch path and the layouts agree to float32 rounding (the tolerance each test
states). On a CUDA device the linear-attention layers of the hybrid model run the flash-linear-attention kernels:
chunked scans whose float32 reduction order depends on the sequence length and the batch layout, so its layouts agree
there only to the kernels' precision."""
from __future__ import annotations

HYBRID_KERNEL_TOL = 1e-3


def score_tolerance(model, cpu_tol: float) -> float:
    on_kernels = model.device.type == "cuda" and not model.supports_edge_blocks
    return max(cpu_tol, HYBRID_KERNEL_TOL) if on_kernels else cpu_tol


def full_prefix_terms(model, prompts, continuations) -> list[list[float]]:
    """Reference log-probabilities: one unmasked, uncached forward of the whole prefix per continuation token."""
    import torch
    out = []
    with torch.no_grad():
        for prompt, continuation in zip(prompts, continuations, strict=True):
            prefix, terms = list(prompt), []
            for token_id in continuation:
                ids = torch.tensor([prefix], dtype=torch.long, device=model.device)
                logits = model.hf_model(input_ids=ids, use_cache=False).logits[0, -1]
                terms.append(float(torch.log_softmax(logits.float(), -1)[token_id]))
                prefix.append(token_id)
            out.append(terms)
    return out
