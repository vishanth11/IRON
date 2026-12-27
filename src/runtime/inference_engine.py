"""CPU-compatible single-window AI inference engine with Phase 4 reliability integration."""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np
import pandas as pd

from src.reliability.ood_detection import score_ood
from src.runtime.input_validator import ValidationOutcome
from src.runtime.inference_validator import validate_inference_frame
from src.runtime.model_loader import LoadedModelBundle
from src.runtime.window_scheduler import InferenceWindow
from src.uncertainty.entropy import predictive_entropy


# Distinct Phase 5 reliability statuses (Section 7)
STATUS_PREDICTION_AVAILABLE = "PREDICTION_AVAILABLE"
STATUS_LOW_RELIABILITY = "LOW_RELIABILITY"
STATUS_HIGH_UNCERTAINTY = "HIGH_UNCERTAINTY"
STATUS_OUT_OF_DISTRIBUTION = "OUT_OF_DISTRIBUTION"
STATUS_INCOMPLETE_INPUT = "INCOMPLETE_INPUT"
STATUS_SENSOR_DATA_STALE = "SENSOR_DATA_STALE"
STATUS_INSUFFICIENT_HISTORY = "INSUFFICIENT_HISTORY"
STATUS_MODEL_ERROR = "MODEL_ERROR"


@dataclass(frozen=True)
class InferenceResult:
    """Structured single-window inference and reliability output."""

    window_id: str
    source_timestamp: pd.Timestamp
    model_version: str
    raw_prediction: int | None
    predicted_condition: str | None
    class_probabilities: dict[str, float] | None
    decision_score: float | None
    predictive_entropy: float | None
    ensemble_disagreement: float | None
    ood_status: str
    ood_anomaly_score: float | None
    data_quality_status: str
    missing_channels: list[str]
    calibration_status: str
    reliability_status: str
    prediction_available: bool
    preprocessing_latency_ms: float
    inference_latency_ms: float
    postprocessing_latency_ms: float
    error_message: str | None = None
    risk_estimation_status: str = "disabled_no_validated_future_labels"


class RuntimeInferenceEngine:
    """Executes local CPU inference with isolated stage timing and reliability gating."""

    def __init__(
        self,
        bundle: LoadedModelBundle,
        *,
        entropy_threshold: float = 0.55,
        abstain_on_ood: bool = False,
    ) -> None:
        self.bundle = bundle
        self.entropy_threshold = float(entropy_threshold)
        self.abstain_on_ood = bool(abstain_on_ood)

    def infer(
        self,
        window: InferenceWindow,
        validation: ValidationOutcome,
    ) -> InferenceResult:
        """Validate window, run stored pipeline + estimator, and attach reliability status."""
        if not window.is_valid:
            rej = window.rejection_status or STATUS_INCOMPLETE_INPUT
            if rej not in {STATUS_INSUFFICIENT_HISTORY, STATUS_SENSOR_DATA_STALE, STATUS_INCOMPLETE_INPUT}:
                rej = STATUS_INCOMPLETE_INPUT
            return InferenceResult(
                window_id=window.window_id,
                source_timestamp=window.source_timestamp,
                model_version=self.bundle.model_version,
                raw_prediction=None,
                predicted_condition=None,
                class_probabilities=None,
                decision_score=None,
                predictive_entropy=None,
                ensemble_disagreement=None,
                ood_status="not_assessed",
                ood_anomaly_score=None,
                data_quality_status=validation.data_quality_status,
                missing_channels=list(validation.missing_channels),
                calibration_status=self.bundle.calibration_status,
                reliability_status=rej,
                prediction_available=False,
                preprocessing_latency_ms=0.0,
                inference_latency_ms=0.0,
                postprocessing_latency_ms=0.0,
                error_message=window.rejection_reason,
            )

        if not validation.is_valid:
            return InferenceResult(
                window_id=window.window_id,
                source_timestamp=window.source_timestamp,
                model_version=self.bundle.model_version,
                raw_prediction=None,
                predicted_condition=None,
                class_probabilities=None,
                decision_score=None,
                predictive_entropy=None,
                ensemble_disagreement=None,
                ood_status="not_assessed",
                ood_anomaly_score=None,
                data_quality_status=validation.data_quality_status,
                missing_channels=list(validation.missing_channels),
                calibration_status=self.bundle.calibration_status,
                reliability_status=STATUS_INCOMPLETE_INPUT,
                prediction_available=False,
                preprocessing_latency_ms=0.0,
                inference_latency_ms=0.0,
                postprocessing_latency_ms=0.0,
                error_message=validation.reason,
            )

        t_prep0 = time.perf_counter_ns()
        try:
            x_in = validate_inference_frame(window.feature_frame, self.bundle.feature_list)
            est = self.bundle.estimator
            if hasattr(est, "steps") and len(est.steps) > 1:
                x_trans = est[:-1].transform(x_in)
                final_est = est.steps[-1][1]
            else:
                x_trans = x_in
                final_est = est
        except Exception as exc:
            prep_ms = (time.perf_counter_ns() - t_prep0) / 1e6
            return InferenceResult(
                window_id=window.window_id,
                source_timestamp=window.source_timestamp,
                model_version=self.bundle.model_version,
                raw_prediction=None,
                predicted_condition=None,
                class_probabilities=None,
                decision_score=None,
                predictive_entropy=None,
                ensemble_disagreement=None,
                ood_status="not_assessed",
                ood_anomaly_score=None,
                data_quality_status="invalid_numeric",
                missing_channels=[],
                calibration_status=self.bundle.calibration_status,
                reliability_status=STATUS_MODEL_ERROR,
                prediction_available=False,
                preprocessing_latency_ms=prep_ms,
                inference_latency_ms=0.0,
                postprocessing_latency_ms=0.0,
                error_message=str(exc),
            )
        prep_ms = (time.perf_counter_ns() - t_prep0) / 1e6

        t_inf0 = time.perf_counter_ns()
        try:
            raw_pred = int(final_est.predict(x_trans)[0])
            probs_dict: dict[str, float] | None = None
            probs_arr: np.ndarray | None = None
            if hasattr(final_est, "predict_proba"):
                probs_arr = np.asarray(final_est.predict_proba(x_trans), dtype=float)
                probs_dict = {"0": float(probs_arr[0, 0]), "1": float(probs_arr[0, 1])}
            dec_score = (
                float(final_est.decision_function(x_trans)[0])
                if hasattr(final_est, "decision_function")
                else None
            )
        except Exception as exc:
            inf_ms = (time.perf_counter_ns() - t_inf0) / 1e6
            return InferenceResult(
                window_id=window.window_id,
                source_timestamp=window.source_timestamp,
                model_version=self.bundle.model_version,
                raw_prediction=None,
                predicted_condition=None,
                class_probabilities=None,
                decision_score=None,
                predictive_entropy=None,
                ensemble_disagreement=None,
                ood_status="not_assessed",
                ood_anomaly_score=None,
                data_quality_status=validation.data_quality_status,
                missing_channels=[],
                calibration_status=self.bundle.calibration_status,
                reliability_status=STATUS_MODEL_ERROR,
                prediction_available=False,
                preprocessing_latency_ms=prep_ms,
                inference_latency_ms=inf_ms,
                postprocessing_latency_ms=0.0,
                error_message=str(exc),
            )
        inf_ms = (time.perf_counter_ns() - t_inf0) / 1e6

        t_post0 = time.perf_counter_ns()
        ent_val = float(predictive_entropy(probs_arr)[0]) if probs_arr is not None else None
        ood_status = "not_assessed"
        ood_score: float | None = None
        if self.bundle.ood_detector is not None:
            ood_df = score_ood(self.bundle.ood_detector, x_in)
            ood_score = float(ood_df["anomaly_score"].iloc[0])
            ood_status = "out_of_distribution" if bool(ood_df["is_unfamiliar"].iloc[0]) else "in_distribution"

        if ood_status == "out_of_distribution":
            rel_status = STATUS_OUT_OF_DISTRIBUTION
            pred_available = not self.abstain_on_ood
        elif ent_val is not None and ent_val > self.entropy_threshold:
            rel_status = STATUS_HIGH_UNCERTAINTY
            pred_available = True
        else:
            rel_status = STATUS_PREDICTION_AVAILABLE
            pred_available = True

        cond_label = self.bundle.target_mapping.get(str(raw_pred), str(raw_pred)) if pred_available else None
        post_ms = (time.perf_counter_ns() - t_post0) / 1e6

        return InferenceResult(
            window_id=window.window_id,
            source_timestamp=window.source_timestamp,
            model_version=self.bundle.model_version,
            raw_prediction=raw_pred if pred_available else None,
            predicted_condition=cond_label,
            class_probabilities=probs_dict if pred_available else None,
            decision_score=dec_score if pred_available else None,
            predictive_entropy=ent_val,
            ensemble_disagreement=None,
            ood_status=ood_status,
            ood_anomaly_score=ood_score,
            data_quality_status=validation.data_quality_status,
            missing_channels=[],
            calibration_status=self.bundle.calibration_status,
            reliability_status=rel_status,
            prediction_available=pred_available,
            preprocessing_latency_ms=prep_ms,
            inference_latency_ms=inf_ms,
            postprocessing_latency_ms=post_ms,
        )
