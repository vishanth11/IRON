"""Reproducible, train-scale-relative stress perturbations for continuous numeric channels."""
from __future__ import annotations

import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def is_binary_indicator(series: pd.Series) -> bool:
    """Return True when a column only contains binary indicator values {0, 1}."""
    unique_vals = set(series.dropna().unique().tolist())
    return bool(unique_vals) and unique_vals.issubset({0, 1, 0.0, 1.0, False, True})


def continuous_numeric_columns(frame: pd.DataFrame, candidates: list[str] | None = None) -> list[str]:
    """Filter out binary indicator columns so numerical noise is never added to flags."""
    cols = candidates or list(frame.columns)
    return [c for c in cols if c in frame.columns and not is_binary_indicator(frame[c])]


def inject_noise(
    x: pd.DataFrame,
    train: pd.DataFrame,
    *,
    level: float,
    kind: str = "gaussian",
    seed: int = 42,
    columns: list[str] | None = None,
    exclude_binary: bool = True,
    channel_levels: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Perturb numeric channels by level * training std; never mutate input or binary indicators."""
    if level < 0 or kind not in {"gaussian", "uniform"}:
        raise ValueError("Invalid noise configuration: level must be >= 0 and kind in {'gaussian', 'uniform'}")
    requested = columns or list(x.columns)
    if set(requested) - set(x.columns) or set(requested) - set(train.columns):
        raise ValueError("Unknown perturbation channel")

    cols = [c for c in requested if not (exclude_binary and is_binary_indicator(train[c]))]
    if not cols:
        raise ValueError("No eligible continuous numeric channels remain for noise injection")

    out = x.copy()
    rng = np.random.default_rng(seed)
    for col in cols:
        col_level = float(channel_levels.get(col, level)) if channel_levels else float(level)
        if col_level < 0:
            raise ValueError(f"Channel noise level for {col} must be nonnegative")
        scale = float(train[col].std(ddof=0))
        scale = scale if np.isfinite(scale) else 0.0
        if kind == "gaussian":
            delta = rng.normal(0.0, col_level * scale, len(x))
        else:
            bound = np.sqrt(3.0) * col_level * scale
            delta = rng.uniform(-bound, bound, len(x))
        out[col] = out[col].to_numpy(dtype=float) + delta
    logger.debug("Injected %s noise (level=%.3f) on %d channels", kind, level, len(cols))
    return out
