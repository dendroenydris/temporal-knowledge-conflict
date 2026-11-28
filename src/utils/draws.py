"""Bounded rejection sampling for draws whose acceptance depends on the tokenizer or the model."""
from __future__ import annotations

from typing import Callable, TypeVar

T = TypeVar("T")


def draw(make: Callable[[], T], ok: Callable[[T], bool], *, tries: int, what: str) -> T:
    """The first make() that ok accepts; raises after `tries` rejected draws."""
    for _ in range(tries):
        x = make()
        if ok(x):
            return x
    raise RuntimeError(f"{what}: no draw accepted in {tries} tries (the tokenizer or model cannot satisfy it; "
                       "pass recorded inputs instead)")
