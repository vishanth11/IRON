"""Bootstrap/seed ensemble uncertainty estimation for classical models."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_sample_weight

from src.models.baseline_models import build_estimator, requires_class_sample_weight
from src.uncertainty.entropy import predictive_entropy


def fit_bootstrap_ensemble(
    model_name: str,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    n_members: int = 10,
    seed: int = 42,
    subsample_fraction: float = 0.85,
) -> list[Any]:
    """Fit a seed + class-preserving subsample ensemble strictly on training data."""
    if x_train.empty or len(x_train) != len(y_train):
        raise ValueError("Training features and labels must be nonempty and aligned")
    if n_members < 2:
        raise ValueError("n_members must be at least 2")
    if not 0.2 <= subsample_fraction <= 1.0:
        raise ValueError("subsample_fraction must be in [0.2, 1.0]")

    y_arr = np.asarray(y_train, dtype=int)
    pos_idx = np.where(y_arr == 1)[0]
    neg_idx = np.where(y_arr == 0)[0]
    if not len(pos_idx) or not len(neg_idx):
        raise ValueError("Both classes must be present in training data for ensemble fitting")

    rng = np.random.default_rng(seed)
    members: list[Any] = []
    for m in range(n_members):
        n_pos_take = max(1, int(round(len(pos_idx) * subsample_fraction)))
        n_neg_take = max(1, int(round(len(neg_idx) * subsample_fraction)))
        chosen_pos = rng.choice(pos_idx, size=n_pos_take, replace=True)
        chosen_neg = rng.choice(neg_idx, size=n_neg_take, replace=True)
        idx = np.sort(np.concatenate([chosen_pos, chosen_neg]))
        xm = x_train.iloc[idx]
        ym = y_train.iloc[idx]
        est = build_estimator(model_name, random_seed=seed + m)
        if not hasattr(est, "predict_proba"):
            raise NotImplementedError(f"Ensemble uncertainty requires predict_proba; {model_name} lacks it")
        fit_kwargs = {}
        if requires_class_sample_weight(model_name):
            fit_kwargs["sample_weight"] = compute_sample_weight("balanced", ym)
        est.fit(xm, ym, **fit_kwargs)
        members.append(est)
    return members


def predict_ensemble_uncertainty(ensemble: list[Any], x: pd.DataFrame) -> pd.DataFrame:
    """Estimate mean probability, probability std, disagreement, and epistemic MI."""
    if not ensemble:
        raise ValueError("Ensemble must contain at least one fitted member")
    if x.empty or x.isna().any().any():
        raise ValueError("Input features must be nonempty and complete")

    member_probs = np.stack([np.asarray(m.predict_proba(x), dtype=float) for m in ensemble], axis=0)
    mean_probs = np.mean(member_probs, axis=0)
    pos_probs = member_probs[:, :, 1]
    mean_pos = np.mean(pos_probs, axis=0)
    std_pos = np.std(pos_probs, axis=0, ddof=1)

    total_entropy = predictive_entropy(mean_probs)
    expected_member_entropy = np.mean(
        np.stack([predictive_entropy(member_probs[m]) for m in range(len(ensemble))], axis=0),
        axis=0,
    )
    epistemic_mi = np.maximum(0.0, total_entropy - expected_member_entropy)

    member_preds = (pos_probs >= 0.5).astype(int)
    majority = (np.mean(member_preds, axis=0) >= 0.5).astype(int)
    disagreement = np.mean(member_preds != majority[None, :], axis=0)

    return pd.DataFrame(
        {
            "mean_prob_positive": mean_pos.astype(float),
            "prob_std_positive": std_pos.astype(float),
            "predictive_entropy_nats": total_entropy.astype(float),
            "expected_member_entropy_nats": expected_member_entropy.astype(float),
            "epistemic_mutual_information_nats": epistemic_mi.astype(float),
            "ensemble_disagreement_rate": disagreement.astype(float),
            "majority_predicted_class": majority.astype(int),
        },
        index=x.index,
    )
