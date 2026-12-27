"""Basic electrical telemetry features; raw waveform transforms are intentionally absent."""
from __future__ import annotations

import pandas as pd


def extract_electrical_features(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    missing = [c for c in columns if c not in frame]
    if missing:
        raise ValueError(f"Electrical columns are missing: {missing}")
    out = pd.DataFrame(index=frame.index)
    for col in columns:
        x = pd.to_numeric(frame[col], errors="coerce")
        out[f"{col}__value"] = x
        out[f"{col}__difference"] = x.diff()
        out[f"{col}__rolling_mean_3"] = x.rolling(3, min_periods=1).mean()
        out[f"{col}__rolling_std_3"] = x.rolling(3, min_periods=2).std()
    return out
