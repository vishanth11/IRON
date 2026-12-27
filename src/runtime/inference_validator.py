"""Tensor and feature-contract validator executed immediately before inference."""
from __future__ import annotations

import numpy as np
import pandas as pd


def validate_inference_frame(frame: pd.DataFrame, expected_features: list[str]) -> pd.DataFrame:
    """Ensure exact 1-row feature shape, ordering, and finite float values."""
    if frame.empty or len(frame) != 1:
        raise ValueError(f"Single-window inference expects 1 row, got {len(frame)}")
    missing = [c for c in expected_features if c not in frame.columns]
    if missing:
        raise ValueError(f"Inference frame missing features: {missing[:5]}")
    ordered = frame[expected_features].astype(float)
    arr = ordered.to_numpy()
    if arr.shape != (1, len(expected_features)) or not np.isfinite(arr).all():
        raise ValueError("Inference tensor contains NaN/inf or invalid shape")
    return ordered
