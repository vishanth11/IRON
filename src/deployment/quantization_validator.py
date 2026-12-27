"""Quantization validation wrapper comparing FP32 vs reduced-precision variants."""
from __future__ import annotations

from typing import Any

import numpy as np

from src.deployment.export_validator import compare_prediction_outputs


def validate_quantized_variant(
    *,
    variant_name: str,
    fp32_preds: np.ndarray,
    fp32_probs: np.ndarray,
    quant_preds: np.ndarray,
    quant_probs: np.ndarray,
    y_true: np.ndarray | None = None,
    prob_atol: float = 0.02,
) -> dict[str, Any]:
    """Validate quantized predictions against FP32 using documented quantization tolerances."""
    report = compare_prediction_outputs(
        variant_name=variant_name,
        ref_preds=fp32_preds,
        ref_probs=fp32_probs,
        cand_preds=quant_preds,
        cand_probs=quant_probs,
        y_true=y_true,
        prob_atol=prob_atol,
    )
    report["acceptable_for_edge"] = bool(
        report["prediction_agreement"] >= 0.995
        and report.get("positive_recall", 1.0) >= (1.0 if y_true is None else 0.95)
    )
    return report
