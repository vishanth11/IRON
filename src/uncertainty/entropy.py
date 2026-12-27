"""Numerically stable predictive entropy and probability-spread utilities."""
from __future__ import annotations

import numpy as np


def _validate_prob_matrix(probabilities: np.ndarray) -> np.ndarray:
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 2 or not len(p) or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Expected nonempty finite nonnegative 2D probability matrix")
    totals = p.sum(axis=1)
    if (totals <= 0).any():
        raise ValueError("Each row must have positive probability mass")
    return p / totals[:, None]


def predictive_entropy(probabilities: np.ndarray) -> np.ndarray:
    """Compute Shannon predictive entropy H(p) in nats; handles zero probabilities."""
    p = _validate_prob_matrix(probabilities)
    return -np.sum(np.where(p > 0.0, p * np.log(np.maximum(p, 1e-15)), 0.0), axis=1)


def normalized_entropy(probabilities: np.ndarray) -> np.ndarray:
    """Compute normalized predictive entropy in [0, 1] relative to log(K)."""
    p = _validate_prob_matrix(probabilities)
    k = p.shape[1]
    if k < 2:
        return np.zeros(len(p), dtype=float)
    return predictive_entropy(p) / float(np.log(k))


def probability_margin(probabilities: np.ndarray) -> np.ndarray:
    """Compute top-1 minus top-2 class probability margin."""
    p = _validate_prob_matrix(probabilities)
    if p.shape[1] < 2:
        return np.ones(len(p), dtype=float)
    sorted_p = np.sort(p, axis=1)
    return sorted_p[:, -1] - sorted_p[:, -2]
