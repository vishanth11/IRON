"""Independent train-fitted novelty/OOD detectors; novelty is not a fault label."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


def fit_ood_detector(x: pd.DataFrame, *, contamination: float | str = "auto", seed: int = 42) -> IsolationForest:
    """Fit an IsolationForest novelty detector strictly on complete training inputs."""
    if x.empty or x.isna().any().any():
        raise ValueError("OOD training data must be nonempty and complete")
    detector = IsolationForest(contamination=contamination, random_state=seed, n_estimators=200)
    detector.fit(x)
    return detector


def score_ood(detector: IsolationForest, x: pd.DataFrame) -> pd.DataFrame:
    """Score inputs with a fitted IsolationForest; incomplete rows fail explicitly."""
    if x.empty or x.isna().any().any():
        raise ValueError("Cannot score empty or incomplete rows as OOD")
    return pd.DataFrame(
        {
            "anomaly_score": (-detector.score_samples(x)).astype(float),
            "is_unfamiliar": (detector.predict(x) == -1),
        },
        index=x.index,
    )


def fit_mahalanobis_detector(
    x: pd.DataFrame,
    *,
    quantile: float = 0.99,
    reg: float = 1e-3,
) -> dict[str, Any]:
    """Fit a regularized standardized Mahalanobis distance detector on training features."""
    if x.empty or x.isna().any().any():
        raise ValueError("Mahalanobis OOD training data must be nonempty and complete")
    if not 0.5 <= quantile < 1.0:
        raise ValueError("quantile must be in [0.5, 1.0)")

    arr = x.to_numpy(dtype=float)
    mean = np.mean(arr, axis=0)
    std = np.std(arr, axis=0, ddof=0)
    safe_std = np.where(std > 1e-12, std, 1.0)
    z = (arr - mean) / safe_std

    cov = np.cov(z, rowvar=False)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]], dtype=float)
    cov_reg = cov + reg * np.eye(cov.shape[0])
    inv_cov = np.linalg.pinv(cov_reg)

    train_dists = np.sqrt(np.maximum(0.0, np.einsum("ij,jk,ik->i", z, inv_cov, z)))
    threshold = float(np.quantile(train_dists, quantile))
    return {
        "features": list(x.columns),
        "mean": mean,
        "safe_std": safe_std,
        "inv_cov": inv_cov,
        "threshold": threshold,
        "quantile": float(quantile),
        "reg": float(reg),
    }


def score_mahalanobis(detector: dict[str, Any], x: pd.DataFrame) -> pd.DataFrame:
    """Compute standardized Mahalanobis distances and threshold flags."""
    if x.empty or x.isna().any().any():
        raise ValueError("Cannot score empty or incomplete rows with Mahalanobis detector")
    cols = detector["features"]
    if list(x.columns) != cols:
        x = x[cols]
    z = (x.to_numpy(dtype=float) - detector["mean"]) / detector["safe_std"]
    dists = np.sqrt(np.maximum(0.0, np.einsum("ij,jk,ik->i", z, detector["inv_cov"], z)))
    return pd.DataFrame(
        {
            "mahalanobis_distance": dists.astype(float),
            "is_unfamiliar_mahalanobis": (dists > float(detector["threshold"])),
            "threshold": float(detector["threshold"]),
        },
        index=x.index,
    )
