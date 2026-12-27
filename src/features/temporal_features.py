"""Past-only lag and rolling features."""
from __future__ import annotations

import pandas as pd


def temporal_features(frame: pd.DataFrame, numeric_columns: list[str], *, lags: tuple[int, ...] = (1, 2),
                      windows: tuple[int, ...] = (3, 6)) -> pd.DataFrame:
    for col in numeric_columns:
        if col not in frame:
            raise ValueError(f"Temporal feature column '{col}' is missing")
    out = pd.DataFrame(index=frame.index)
    for col in numeric_columns:
        values = pd.to_numeric(frame[col], errors="coerce")
        out[f"{col}__current"] = values
        for lag in lags:
            if lag < 1:
                raise ValueError("Lags must be positive to prevent future leakage")
            out[f"{col}__lag_{lag}"] = values.shift(lag)
        for window in windows:
            if window < 1:
                raise ValueError("Windows must be positive")
            rolling = values.rolling(window, min_periods=1)
            out[f"{col}__mean_{window}"] = rolling.mean()
            out[f"{col}__std_{window}"] = rolling.std()
            out[f"{col}__min_{window}"] = rolling.min()
            out[f"{col}__max_{window}"] = rolling.max()
    return out
