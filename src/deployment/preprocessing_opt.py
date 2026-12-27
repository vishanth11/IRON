"""Optimized vector preprocessing matching Phase 3/5 StandardScaler semantics."""
from __future__ import annotations

import numpy as np
import pandas as pd


class PrecomputedStandardizer:
    """Zero-DataFrame-overhead vectorized standardizer matching sklearn StandardScaler."""

    def __init__(self, feature_names: list[str], mean: np.ndarray, scale: np.ndarray, *, dtype=np.float32) -> None:
        self.feature_names = list(feature_names)
        self.mean = np.asarray(mean, dtype=dtype)
        safe_scale = np.where(np.asarray(scale, dtype=dtype) == 0, 1.0, np.asarray(scale, dtype=dtype))
        self.inv_scale = (1.0 / safe_scale).astype(dtype)
        self.dtype = dtype
        if self.mean.shape != (len(self.feature_names),) or self.inv_scale.shape != (len(self.feature_names),):
            raise ValueError("Standardizer parameter shape mismatch")

    def transform_array(self, arr: np.ndarray) -> np.ndarray:
        x = np.asarray(arr, dtype=self.dtype)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.shape[1] != len(self.feature_names):
            raise ValueError(f"Expected {len(self.feature_names)} features, got {x.shape[1]}")
        if not np.isfinite(x).all():
            raise ValueError("Non-finite value in edge preprocessing input")
        return (x - self.mean) * self.inv_scale

    def transform_dict(self, values: dict[str, float]) -> np.ndarray:
        row = np.array([values[f] for f in self.feature_names], dtype=self.dtype).reshape(1, -1)
        return self.transform_array(row)

    def transform_frame(self, df: pd.DataFrame) -> np.ndarray:
        return self.transform_array(df[self.feature_names].to_numpy(dtype=self.dtype))
