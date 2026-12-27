"""Edge input validation and tensor adaptation without training dependencies."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


class EdgeInputAdapter:
    """Converts dict, DataFrame, or ndarray inputs into validated float32[batch, n_features]."""

    def __init__(self, feature_names: list[str]) -> None:
        if not feature_names:
            raise ValueError("feature_names must be nonempty")
        self.feature_names = list(feature_names)
        self.n_features = len(self.feature_names)

    def adapt(self, data: dict[str, Any] | pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(data, dict):
            missing = [f for f in self.feature_names if f not in data]
            if missing:
                raise ValueError(f"Missing required features: {missing[:5]}")
            arr = np.array([[float(data[f]) for f in self.feature_names]], dtype=np.float32)
        elif isinstance(data, pd.DataFrame):
            missing = [f for f in self.feature_names if f not in data.columns]
            if missing:
                raise ValueError(f"DataFrame missing required features: {missing[:5]}")
            arr = data[self.feature_names].to_numpy(dtype=np.float32)
        else:
            arr = np.asarray(data, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)

        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] != self.n_features:
            raise ValueError(f"Expected 2D input (*, {self.n_features}), got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("Edge input contains NaN or infinite values")
        return np.ascontiguousarray(arr, dtype=np.float32)
