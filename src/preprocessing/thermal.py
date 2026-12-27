"""Thermal-value and discrete-condition processing with separate semantics."""
from __future__ import annotations

import pandas as pd


def process_thermal(frame: pd.DataFrame, *, continuous_columns: list[str] | None = None,
                    indicator_columns: list[str] | None = None, rolling_window: int = 3) -> pd.DataFrame:
    continuous_columns = continuous_columns or []
    indicator_columns = indicator_columns or []
    missing = [c for c in continuous_columns + indicator_columns if c not in frame]
    if missing:
        raise ValueError(f"Thermal/condition columns are missing: {missing}")
    out = pd.DataFrame(index=frame.index)
    for col in continuous_columns:
        values = pd.to_numeric(frame[col], errors="coerce")
        out[col] = values
        out[f"{col}__mean_{rolling_window}"] = values.rolling(rolling_window, min_periods=1).mean()
        out[f"{col}__slope_per_observation"] = values.diff()
        out[f"{col}__rolling_max"] = values.rolling(rolling_window, min_periods=1).max()
    for col in indicator_columns:
        values = frame[col]
        out[col] = values
        out[f"{col}__previous"] = values.shift(1)
        out[f"{col}__changed"] = values.ne(values.shift(1)).fillna(False).astype("int8")
        out[f"{col}__abnormal_persistence"] = values.astype("string").eq("1").rolling(rolling_window, min_periods=1).sum()
    return out
