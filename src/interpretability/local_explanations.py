"""Local prediction-level explanations reported as model attributions, not physical causes."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def explain_linear_row(model: Any, row: pd.DataFrame) -> pd.DataFrame:
    """Explain one binary linear decision score using transformed feature contributions."""
    if len(row) != 1:
        raise ValueError("Exactly one row is required")
    base = model.named_steps.get("model", model) if hasattr(model, "named_steps") else model
    if not hasattr(base, "coef_"):
        raise NotImplementedError("Local contribution is implemented for linear estimators only")
    transformed = model[:-1].transform(row) if hasattr(model, "steps") else row.to_numpy()
    coef = np.asarray(base.coef_, dtype=float)[0]
    contributions = np.asarray(transformed, dtype=float)[0] * coef
    result = pd.DataFrame(
        {
            "feature": list(row.columns),
            "input_value": row.iloc[0].values,
            "score_contribution": contributions,
        }
    )
    return result.sort_values("score_contribution", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)


def explain_prediction(
    model: Any,
    row: pd.DataFrame,
    background: pd.DataFrame | None = None,
    *,
    model_version: str,
    sample_id: str,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Generate a traceable local explanation for linear or non-linear classifiers."""
    if len(row) != 1:
        raise ValueError("Exactly one row is required for local explanation")
    if row.isna().any().any():
        raise ValueError("Cannot explain an incomplete row with NaN values")

    predicted_class = int(model.predict(row)[0])
    predicted_prob = (
        float(model.predict_proba(row)[0, 1]) if hasattr(model, "predict_proba") else None
    )
    decision_score = (
        float(model.decision_function(row)[0]) if hasattr(model, "decision_function") else None
    )

    base = model.named_steps.get("model", model) if hasattr(model, "named_steps") else model
    if hasattr(base, "coef_"):
        if background is not None and not background.empty:
            z_row = np.asarray(model[:-1].transform(row), dtype=float)[0] if hasattr(model, "steps") else row.to_numpy(dtype=float)[0]
            z_bg = np.asarray(model[:-1].transform(background), dtype=float) if hasattr(model, "steps") else background.to_numpy(dtype=float)
            coef = np.asarray(base.coef_, dtype=float)[0]
            contribs = (z_row - np.mean(z_bg, axis=0)) * coef
            method = "exact_linear_shapley_relative_to_training_mean"
        else:
            linear_df = explain_linear_row(model, row)
            contribs = linear_df.set_index("feature").loc[row.columns, "score_contribution"].to_numpy(dtype=float)
            method = "linear_standardized_score_contribution"
        table = pd.DataFrame(
            {
                "feature": list(row.columns),
                "feature_value": row.iloc[0].to_numpy(dtype=float),
                "attribution": contribs.astype(float),
            }
        ).sort_values("attribution", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)
    else:
        if background is None or background.empty:
            raise ValueError("Background DataFrame is required for non-linear local sensitivity explanation")
        medians = background[row.columns].median(numeric_only=True)
        base_prob = predicted_prob if predicted_prob is not None else decision_score
        if base_prob is None:
            raise NotImplementedError("Model must expose predict_proba or decision_function")
        deltas: list[float] = []
        for col in row.columns:
            perturbed = row.copy()
            perturbed[col] = float(medians[col])
            p_alt = float(model.predict_proba(perturbed)[0, 1]) if hasattr(model, "predict_proba") else float(model.decision_function(perturbed)[0])
            deltas.append(float(base_prob - p_alt))
        method = "single_feature_background_median_replacement_delta"
        table = pd.DataFrame(
            {
                "feature": list(row.columns),
                "feature_value": row.iloc[0].to_numpy(dtype=float),
                "attribution": deltas,
            }
        ).sort_values("attribution", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)

    return {
        "sample_id": sample_id,
        "timestamp": timestamp,
        "model_version": model_version,
        "predicted_class": predicted_class,
        "predicted_probability_positive": predicted_prob,
        "decision_score": decision_score,
        "explanation_method": method,
        "causal_disclaimer": "Statistical model attribution only; does not establish physical fault causation.",
        "contributions": table,
    }
