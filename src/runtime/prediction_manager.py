"""Cohesive prediction manager pairing inference, smoothing, and local explanation."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
import uuid

from src.interpretability.local_explanations import explain_prediction
from src.runtime.inference_engine import InferenceResult, RuntimeInferenceEngine
from src.runtime.input_validator import ValidationOutcome
from src.runtime.temporal_smoother import SmoothedOutcome, TemporalPredictionSmoother
from src.runtime.window_scheduler import InferenceWindow


@dataclass(frozen=True)
class ManagedPrediction:
    """Complete prediction artifact persisted to SQLite and sent to monitoring/dashboard."""

    prediction_id: str
    session_id: str
    source_timestamp: str
    processing_timestamp: str
    inference: InferenceResult
    smoothing: SmoothedOutcome
    top_feature_attributions: list[dict[str, Any]]


class PredictionManager:
    """Coordinates inference, temporal smoothing, and lightweight local feature attribution."""

    def __init__(
        self,
        engine: RuntimeInferenceEngine,
        smoother: TemporalPredictionSmoother,
        *,
        include_local_explanations: bool = True,
    ) -> None:
        self.engine = engine
        self.smoother = smoother
        self.include_local_explanations = include_local_explanations

    def reset(self) -> None:
        self.smoother.reset()

    def predict_step(
        self,
        *,
        session_id: str,
        window: InferenceWindow,
        validation: ValidationOutcome,
    ) -> ManagedPrediction:
        inf = self.engine.infer(window, validation)
        prob_pos = inf.class_probabilities.get("1") if inf.class_probabilities else None
        smooth = self.smoother.update(
            inf.raw_prediction,
            prob_positive=prob_pos,
            source_timestamp=inf.source_timestamp,
        )

        top_attrs: list[dict[str, Any]] = []
        if self.include_local_explanations and inf.prediction_available and window.is_valid and validation.is_valid:
            try:
                expl = explain_prediction(
                    self.engine.bundle.estimator,
                    window.feature_frame[self.engine.bundle.feature_list].astype(float),
                    self.engine.bundle.train_background,
                    model_version=self.engine.bundle.model_version,
                    sample_id=window.window_id,
                    timestamp=str(window.source_timestamp),
                )
                top_attrs = expl["contributions"].head(5).to_dict(orient="records")
            except Exception:
                top_attrs = []

        return ManagedPrediction(
            prediction_id=f"pred_{uuid.uuid4().hex[:12]}",
            session_id=session_id,
            source_timestamp=inf.source_timestamp.isoformat(),
            processing_timestamp=datetime.now(timezone.utc).isoformat(),
            inference=inf,
            smoothing=smooth,
            top_feature_attributions=top_attrs,
        )
