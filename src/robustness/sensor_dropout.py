"""Explicit sensor-loss and indicator-corruption stress transformations."""
from __future__ import annotations

import numpy as np
import pandas as pd


def dropout(
    x: pd.DataFrame,
    columns: list[str],
    *,
    mode: str = "nan",
    train_medians: pd.Series | None = None,
) -> pd.DataFrame:
    """Mark loss as NaN (default), zero, or explicitly median-impute for a declared policy test."""
    if not columns or set(columns) - set(x.columns):
        raise ValueError("Dropout columns must exist in input DataFrame")
    out = x.copy()
    if mode == "nan":
        out.loc[:, columns] = float("nan")
    elif mode == "zero":
        out.loc[:, columns] = 0.0
    elif mode == "median" and train_medians is not None:
        missing_meds = set(columns) - set(train_medians.index)
        if missing_meds:
            raise ValueError(f"Missing training medians for columns: {sorted(missing_meds)}")
        out.loc[:, columns] = train_medians[columns].to_numpy(dtype=float)
    else:
        raise ValueError("Use mode='nan', mode='zero', or provide training medians for mode='median'")
    return out


def temporary_dropout_interval(
    x: pd.DataFrame,
    columns: list[str],
    *,
    start_pos: int,
    length: int,
    mode: str = "nan",
    train_medians: pd.Series | None = None,
) -> pd.DataFrame:
    """Drop a contiguous slice of rows to simulate temporary sensor outage."""
    if start_pos < 0 or length < 1 or start_pos >= len(x):
        raise ValueError("Invalid dropout interval bounds")
    if not columns or set(columns) - set(x.columns):
        raise ValueError("Dropout columns must exist in input DataFrame")
    out = x.copy()
    end_pos = min(len(x), start_pos + length)
    idx = out.index[start_pos:end_pos]
    if mode == "nan":
        out.loc[idx, columns] = float("nan")
    elif mode == "zero":
        out.loc[idx, columns] = 0.0
    elif mode == "median" and train_medians is not None:
        out.loc[idx, columns] = train_medians[columns].to_numpy(dtype=float)
    else:
        raise ValueError("Invalid mode for temporary dropout")
    return out


def flip_binary_indicator(
    x: pd.DataFrame,
    column: str,
    *,
    flip_rate: float,
    seed: int = 42,
) -> pd.DataFrame:
    """Randomly toggle a binary {0, 1} indicator at a controlled rate."""
    if column not in x.columns:
        raise ValueError(f"Column '{column}' missing")
    if not 0.0 <= flip_rate <= 1.0:
        raise ValueError("flip_rate must be in [0, 1]")
    out = x.copy()
    rng = np.random.default_rng(seed)
    mask = rng.random(len(x)) < flip_rate
    vals = out[column].to_numpy(dtype=float).copy()
    vals[mask] = 1.0 - vals[mask]
    out[column] = vals
    return out
