"""Probability distribution and score-vs-error diagnostics."""
from __future__ import annotations

import numpy as np
import pandas as pd


def probability_vs_error_bins(
    y_true,
    y_pred,
    probabilities,
    *,
    bins: int = 10,
) -> pd.DataFrame:
    """Group predictions by maximum model probability and report empirical error rate."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    probs = np.asarray(probabilities, dtype=float)
    if probs.ndim == 2:
        max_p = np.max(probs, axis=1)
    elif probs.ndim == 1:
        max_p = np.maximum(probs, 1.0 - probs)
    else:
        raise ValueError("probabilities must be 1D or 2D")
    if not (len(yt) == len(yp) == len(max_p)) or not len(yt):
        raise ValueError("Aligned nonempty inputs required")

    edges = np.linspace(0.5, 1.0, bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (max_p >= lo) & ((max_p < hi) if hi < 1.0 else (max_p <= hi))
        if mask.any():
            acc = float(np.mean(yt[mask] == yp[mask]))
            rows.append(
                {
                    "score_bin_lower": float(lo),
                    "score_bin_upper": float(hi),
                    "count": int(mask.sum()),
                    "mean_max_model_score": float(np.mean(max_p[mask])),
                    "empirical_accuracy": acc,
                    "empirical_error_rate": float(1.0 - acc),
                    "positive_labels_in_bin": int(np.sum(yt[mask] == 1)),
                }
            )
    return pd.DataFrame(rows)
