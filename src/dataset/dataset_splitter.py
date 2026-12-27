"""Chronological split utilities that keep a temporal gap between partitions."""
from __future__ import annotations

import pandas as pd


def chronological_split(frame: pd.DataFrame, timestamp_column: str, *, train_fraction: float = 0.6,
                        validation_fraction: float = 0.2, gap: int = 0) -> dict[str, pd.DataFrame]:
    if timestamp_column not in frame:
        raise ValueError(f"Timestamp column '{timestamp_column}' is missing")
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1 or train_fraction + validation_fraction >= 1:
        raise ValueError("Split fractions must be positive and sum to less than one")
    if gap < 0:
        raise ValueError("gap cannot be negative")
    ordered = frame.sort_values(timestamp_column).reset_index(drop=True)
    n = len(ordered)
    train_end = int(n * train_fraction)
    val_end = int(n * (train_fraction + validation_fraction))
    train = ordered.iloc[:train_end].copy()
    validation = ordered.iloc[min(n, train_end+gap):val_end].copy()
    test = ordered.iloc[min(n, val_end+gap):].copy()
    return {"train": train, "validation": validation, "test": test}
