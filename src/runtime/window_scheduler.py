"""Timestamp-aware inference window scheduler across electrical and thermal buffers."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.runtime.ring_buffer import MeasurementRingBuffer


@dataclass(frozen=True)
class InferenceWindow:
    """Validated, synchronized single-row or multi-step feature window for AI inference."""

    window_id: str
    source_timestamp: pd.Timestamp
    modality: str
    feature_frame: pd.DataFrame
    feature_values: dict[str, float]
    quality_flags: dict[str, Any]
    time_alignment_delta_seconds: float
    is_stale: bool
    is_valid: bool
    rejection_status: str | None = None
    rejection_reason: str | None = None


class WindowScheduler:
    """Constructs synchronized inference windows from electrical and thermal ring buffers."""

    def __init__(
        self,
        *,
        required_modality: str,
        electrical_features: list[str],
        thermal_features: list[str],
        min_history: int = 1,
        alignment_tolerance_seconds: float = 900.0,
    ) -> None:
        if required_modality not in {"electrical_only", "thermal_only", "multimodal"}:
            raise ValueError(f"Unsupported modality: {required_modality}")
        if min_history < 1:
            raise ValueError("min_history must be >= 1")
        self.required_modality = required_modality
        self.electrical_features = list(electrical_features)
        self.thermal_features = list(thermal_features)
        self.min_history = min_history
        self.alignment_tolerance_seconds = float(alignment_tolerance_seconds)
        self.windows_generated: int = 0
        self.windows_rejected: int = 0

    def reset(self) -> None:
        self.windows_generated = 0
        self.windows_rejected = 0

    def build_window(
        self,
        *,
        window_id: str,
        reference_timestamp: pd.Timestamp,
        electrical_buffer: MeasurementRingBuffer,
        thermal_buffer: MeasurementRingBuffer,
    ) -> InferenceWindow:
        """Assemble an inference window if required buffers, alignment, and history pass."""
        ref = pd.Timestamp(reference_timestamp)
        need_el = self.required_modality in {"electrical_only", "multimodal"}
        need_th = self.required_modality in {"thermal_only", "multimodal"}

        if need_el and len(electrical_buffer) < self.min_history:
            self.windows_rejected += 1
            return InferenceWindow(
                window_id=window_id,
                source_timestamp=ref,
                modality=self.required_modality,
                feature_frame=pd.DataFrame(),
                feature_values={},
                quality_flags={},
                time_alignment_delta_seconds=0.0,
                is_stale=False,
                is_valid=False,
                rejection_status="INSUFFICIENT_HISTORY",
                rejection_reason=f"Electrical buffer length {len(electrical_buffer)} < {self.min_history}",
            )
        if need_th and len(thermal_buffer) < self.min_history:
            self.windows_rejected += 1
            return InferenceWindow(
                window_id=window_id,
                source_timestamp=ref,
                modality=self.required_modality,
                feature_frame=pd.DataFrame(),
                feature_values={},
                quality_flags={},
                time_alignment_delta_seconds=0.0,
                is_stale=False,
                is_valid=False,
                rejection_status="INSUFFICIENT_HISTORY",
                rejection_reason=f"Thermal buffer length {len(thermal_buffer)} < {self.min_history}",
            )

        merged_vals: dict[str, float] = {}
        merged_flags: dict[str, Any] = {}
        max_delta = 0.0
        any_stale = False

        if need_el:
            el_obs, el_age, el_stale = electrical_buffer.latest_at_or_before(
                ref, tolerance_seconds=self.alignment_tolerance_seconds
            )
            if el_obs is None:
                self.windows_rejected += 1
                return InferenceWindow(
                    window_id=window_id, source_timestamp=ref, modality=self.required_modality,
                    feature_frame=pd.DataFrame(), feature_values={}, quality_flags={},
                    time_alignment_delta_seconds=0.0, is_stale=True, is_valid=False,
                    rejection_status="INCOMPLETE_INPUT", rejection_reason="No electrical observation at or before timestamp",
                )
            if el_stale:
                any_stale = True
            max_delta = max(max_delta, float(el_age or 0.0))
            for col in self.electrical_features:
                merged_vals[col] = el_obs.values.get(col, float("nan"))
            merged_flags.update(el_obs.quality_flags)

        if need_th:
            th_obs, th_age, th_stale = thermal_buffer.latest_at_or_before(
                ref, tolerance_seconds=self.alignment_tolerance_seconds
            )
            if th_obs is None:
                self.windows_rejected += 1
                return InferenceWindow(
                    window_id=window_id, source_timestamp=ref, modality=self.required_modality,
                    feature_frame=pd.DataFrame(), feature_values={}, quality_flags={},
                    time_alignment_delta_seconds=0.0, is_stale=True, is_valid=False,
                    rejection_status="INCOMPLETE_INPUT", rejection_reason="No thermal observation at or before timestamp",
                )
            if th_stale:
                any_stale = True
            max_delta = max(max_delta, float(th_age or 0.0))
            for col in self.thermal_features:
                merged_vals[col] = th_obs.values.get(col, float("nan"))
            merged_flags.update(th_obs.quality_flags)

        if any_stale:
            self.windows_rejected += 1
            return InferenceWindow(
                window_id=window_id, source_timestamp=ref, modality=self.required_modality,
                feature_frame=pd.DataFrame(), feature_values=merged_vals, quality_flags=merged_flags,
                time_alignment_delta_seconds=max_delta, is_stale=True, is_valid=False,
                rejection_status="SENSOR_DATA_STALE",
                rejection_reason=f"Modality observation older than tolerance ({max_delta:.1f}s > {self.alignment_tolerance_seconds:.1f}s)",
            )

        ordered_cols = (
            self.electrical_features
            if self.required_modality == "electrical_only"
            else self.thermal_features
            if self.required_modality == "thermal_only"
            else self.electrical_features + self.thermal_features
        )
        frame = pd.DataFrame([{c: merged_vals.get(c, float("nan")) for c in ordered_cols}], columns=ordered_cols)
        self.windows_generated += 1
        return InferenceWindow(
            window_id=window_id,
            source_timestamp=ref,
            modality=self.required_modality,
            feature_frame=frame,
            feature_values=merged_vals,
            quality_flags=merged_flags,
            time_alignment_delta_seconds=max_delta,
            is_stale=False,
            is_valid=True,
        )
