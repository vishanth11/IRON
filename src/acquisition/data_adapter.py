"""Configurable source-to-canonical column mapping."""
from __future__ import annotations

import pandas as pd


def apply_column_mapping(frame: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    """Rename source columns to canonical names after validating the mapping."""
    missing = sorted(set(mapping) - set(frame.columns))
    if missing:
        raise ValueError(f"Mapped source columns not found: {missing}")
    targets = list(mapping.values())
    if len(targets) != len(set(targets)):
        raise ValueError("Column mapping contains duplicate canonical names.")
    return frame.rename(columns=mapping)
