"""Predicates on the state table of `Known`: each maps the state frame to a boolean Series."""
from __future__ import annotations

import pandas as pd


def unique_holder(s: pd.DataFrame) -> pd.Series:
    """Exactly one applicable holder at the state."""
    return s["holder"].notna()


def known_at(s: pd.DataFrame) -> pd.Series:
    """The native answer names the applicable holder."""
    return s["relation"] == "asked"


def wrong_period(s: pd.DataFrame) -> pd.Series:
    """The native answer names a holder of the history from another period (answered_time gives T_w)."""
    return s["relation"] == "other_holder"
