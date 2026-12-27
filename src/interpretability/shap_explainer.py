"""SHAP and exact linear Shapley attribution with strict dimension and dependency checks."""
from __future__ import annotations

import importlib.util
import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def shap_package_available() -> bool:
    """Return True if the optional third-party `shap` library is installed."""
    return importlib.util.find_spec("shap") is not None


def exact_linear_shapley(
    model: Any,
    x: pd.DataFrame,
    background: pd.DataFrame,
) -> dict[str, Any]:
    """Compute exact interventional Shapley values in log-odds / margin space for linear models.

    For a linear score f(z) = b + sum_j w_j z_j on standardized inputs z = T(x),
    the exact interventional Shapley value is phi_j(x) = w_j * (z_j - E_bg[z_j]).
    """
    if x.empty or background.empty:
        raise ValueError("Evaluation and background DataFrames must be nonempty")
    if list(x.columns) != list(background.columns):
        raise ValueError("Evaluation and background columns must match in order")
    if x.isna().any().any() or background.isna().any().any():
        raise ValueError("Inputs to linear Shapley calculation must be complete (no NaNs)")

    base = model.named_steps.get("model", model) if hasattr(model, "named_steps") else model
    if not hasattr(base, "coef_") or not hasattr(base, "intercept_"):
        raise NotImplementedError("Exact linear Shapley requires coef_ and intercept_")

    if hasattr(model, "steps") and len(model.steps) > 1:
        z_x = np.asarray(model[:-1].transform(x), dtype=float)
        z_bg = np.asarray(model[:-1].transform(background), dtype=float)
    else:
        z_x = x.to_numpy(dtype=float)
        z_bg = background.to_numpy(dtype=float)

    weights = np.asarray(base.coef_, dtype=float)[0]
    intercept = float(np.asarray(base.intercept_, dtype=float)[0])
    if z_x.shape[1] != len(weights):
        raise ValueError("Transformed feature dimension does not match model weights")

    z_bg_mean = np.mean(z_bg, axis=0)
    shap_values = (z_x - z_bg_mean) * weights[None, :]
    base_value = float(intercept + np.dot(weights, z_bg_mean))
    reconstructed_margin = base_value + shap_values.sum(axis=1)
    model_margin = intercept + z_x @ weights
    max_additivity_error = float(np.max(np.abs(reconstructed_margin - model_margin)))

    if shap_values.shape != (len(x), x.shape[1]):
        raise RuntimeError("Unexpected Shapley output shape")

    mean_abs = np.mean(np.abs(shap_values), axis=0)
    summary = (
        pd.DataFrame(
            {
                "feature": list(x.columns),
                "mean_abs_shap_margin": mean_abs.astype(float),
                "mean_signed_shap_margin": np.mean(shap_values, axis=0).astype(float),
            }
        )
        .sort_values("mean_abs_shap_margin", ascending=False)
        .reset_index(drop=True)
    )
    return {
        "status": "computed",
        "method": "exact_linear_shapley_margin_space",
        "shap_package_used": False,
        "background_rows": int(len(background)),
        "evaluated_rows": int(len(x)),
        "n_features": int(x.shape[1]),
        "base_value_margin": base_value,
        "max_additivity_error": max_additivity_error,
        "values": shap_values,
        "summary": summary,
    }


def explain_with_shap(
    model: Any,
    x: pd.DataFrame,
    background: pd.DataFrame,
    *,
    max_background: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute SHAP explanations when compatible; never fabricate unsupported SHAP outputs."""
    if x.empty or background.empty:
        raise ValueError("Evaluation and background DataFrames must be nonempty")
    bg = (
        background.sample(n=max_background, random_state=seed)
        if len(background) > max_background
        else background
    )
    base = model.named_steps.get("model", model) if hasattr(model, "named_steps") else model

    if hasattr(base, "coef_") and hasattr(base, "intercept_"):
        return exact_linear_shapley(model, x, bg)

    if shap_package_available():
        import shap  # type: ignore

        explainer = shap.TreeExplainer(base)
        raw_vals = explainer.shap_values(x)
        if isinstance(raw_vals, list):
            arr = np.asarray(raw_vals[-1], dtype=float)
        else:
            arr = np.asarray(raw_vals, dtype=float)
            if arr.ndim == 3:
                arr = arr[:, :, -1]
        if arr.shape != (len(x), x.shape[1]):
            raise ValueError(f"SHAP output shape {arr.shape} != expected {(len(x), x.shape[1])}")
        summary = (
            pd.DataFrame(
                {
                    "feature": list(x.columns),
                    "mean_abs_shap": np.mean(np.abs(arr), axis=0).astype(float),
                }
            )
            .sort_values("mean_abs_shap", ascending=False)
            .reset_index(drop=True)
        )
        return {
            "status": "computed",
            "method": "shap.TreeExplainer",
            "shap_package_used": True,
            "background_rows": int(len(bg)),
            "evaluated_rows": int(len(x)),
            "n_features": int(x.shape[1]),
            "values": arr,
            "summary": summary,
        }

    logger.info("Optional `shap` package is unavailable for non-linear model %s", type(base).__name__)
    return {
        "status": "unavailable_dependency",
        "method": "shap_tree_explainer_not_installed",
        "shap_package_used": False,
        "reason": f"Optional `shap` package is not installed for {type(base).__name__}; use permutation or local sensitivity attribution.",
        "background_rows": int(len(bg)),
        "evaluated_rows": int(len(x)),
        "n_features": int(x.shape[1]),
        "values": None,
        "summary": pd.DataFrame(columns=["feature", "mean_abs_shap"]),
    }
