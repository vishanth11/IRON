"""Model-agnostic, model-native, and linear-coefficient attribution helpers."""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from src.interpretability.permutation_importance import compute_permutation_importance

LOG = logging.getLogger(__name__)


def permutation_importances(
    model: Any,
    x: pd.DataFrame,
    y: pd.Series,
    *,
    scoring: str = "f1_macro",
    repeats: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Return validation-population permutation importance (mean and standard deviation)."""
    return compute_permutation_importance(
        model, x, y, scoring=scoring, repeats=repeats, seed=seed
    )[["feature", "importance_mean", "importance_std"]]


def native_importance(model: Any, features: list[str]) -> pd.DataFrame:
    """Extract coefficients or tree importance where present; otherwise return empty."""
    base = model.named_steps.get("model", model) if hasattr(model, "named_steps") else model
    if hasattr(base, "coef_"):
        values = np.abs(np.asarray(base.coef_, dtype=float)[0])
        method = "absolute coefficient (scaled inputs where pipeline scales)"
    elif hasattr(base, "feature_importances_"):
        values = np.asarray(base.feature_importances_, dtype=float)
        method = "native impurity importance"
    else:
        return pd.DataFrame(columns=["feature", "importance", "method"])
    if len(values) != len(features):
        raise ValueError("Native importance dimensions do not match feature names")
    return (
        pd.DataFrame({"feature": features, "importance": values, "method": method})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def coefficient_analysis(model: Any, features: list[str]) -> pd.DataFrame:
    """Extract signed coefficients and directionality for linear pipelines."""
    base = model.named_steps.get("model", model) if hasattr(model, "named_steps") else model
    if not hasattr(base, "coef_"):
        raise NotImplementedError("Coefficient analysis requires a linear model with coef_")
    coef = np.asarray(base.coef_, dtype=float)[0]
    if len(coef) != len(features):
        raise ValueError("Coefficient dimensions do not match feature names")
    clipped = np.clip(coef, -20.0, 20.0)
    return (
        pd.DataFrame(
            {
                "feature": features,
                "coefficient": coef,
                "abs_coefficient": np.abs(coef),
                "odds_ratio_per_unit": np.exp(clipped),
                "direction": np.where(coef >= 0, "positive_score_association", "negative_score_association"),
                "causal_disclaimer": "statistical association only; not physical causation",
            }
        )
        .sort_values("abs_coefficient", ascending=False)
        .reset_index(drop=True)
    )
