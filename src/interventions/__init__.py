"""Model surgery engine: token positions, residual patches and capture, attention-edge blocks, per-head attention edits,
and the cached execution engine that runs them."""
from src.interventions.edges import Blocking, EdgeBlock, PositionSet, causal_mask
from src.interventions.engine import Row, RowResult, memory_score_chunk, run
from src.interventions.heads import HeadEdits, record_heads
from src.interventions.hooks import INPUT, Patch, Patching, block_output, capture, output_hooks, resume
from src.interventions.positions import (PromptPositions, locate, prompt_positions, schedule_literals,
                                         special_token_ids, write_aligned)

__all__ = ["INPUT", "Blocking", "EdgeBlock", "HeadEdits", "Patch", "Patching", "PositionSet", "PromptPositions", "Row",
           "RowResult", "block_output", "memory_score_chunk", "capture", "causal_mask", "locate", "output_hooks",
           "prompt_positions", "record_heads", "resume", "run", "schedule_literals", "special_token_ids",
           "write_aligned"]
