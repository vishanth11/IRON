"""Bias and linear sensor-drift stress tests scaled to training variability."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.robustness.noise_injection import is_binary_indicator


def apply_drift(
    x: pd.DataFrame,
    train: pd.DataFrame,
    *,
    end_level: float,
    start_level: float = 0.0,
    mode: str = "linear",
    columns: list[str] | None = None,
    exclude_binary: bool = True,
) -> pd.DataFrame:
    """Apply linear or persistent bias drift in units of training standard deviation."""
    if end_level < 0 or start_level < 0:
        raise ValueError("Drift levels must be nonnegative")
    if mode not in {"linear", "constant"}:
        raise ValueError("mode must be 'linear' or 'constant'")
    requested = columns or list(x.columns)
    if set(requested) - set(x.columns) or set(requested) - set(train.columns):
        raise ValueError("Unknown drift channel")

    cols = [c for c in requested if not (exclude_binary and is_binary_indicator(train[c]))]
    if not cols:
        raise ValueError("No eligible continuous numeric channels remain for drift simulation")

    out = x.copy()
    profile = (
        np.linspace(start_level, end_level, len(x))
        if mode == "linear"
        else np.full(len(x), end_level, dtype=float)
    )
    for col in cols:
        scale = float(train[col].std(ddof=0))
        scale = scale if np.isfinite(scale) else 0.0
        out[col] = out[col].to_numpy(dtype=float) + profile * scale
    return out
