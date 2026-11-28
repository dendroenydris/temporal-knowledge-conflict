"""Seeded hashes: reproducible keys, seeds and orders from the parts that name a draw."""
from __future__ import annotations

import hashlib


def seeded_key(*parts) -> str:
    """sha256 hex of the parts joined by "|"."""
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()


def seeded_int(*parts, digits: int) -> int:
    """The integer of the first ``digits`` hex digits of seeded_key(*parts)."""
    return int(seeded_key(*parts)[:digits], 16)


def seeded_order(items, *parts) -> list:
    """``items`` sorted by seeded_key(*parts, item): a seeded order, such as the subjects dealt into folds."""
    return sorted(items, key=lambda x: seeded_key(*parts, x))
