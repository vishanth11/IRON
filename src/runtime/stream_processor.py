"""Sequential stream processor managing electrical/thermal buffers and windowing."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.acquisition.stream_interface import MeasurementEvent
from src.runtime.input_validator import RuntimeInputValidator, ValidationOutcome
from src.runtime.ring_buffer import MeasurementRingBuffer
from src.runtime.timestamp_manager import RuntimeTimestampManager, TimestampAssessment
from src.runtime.window_scheduler import InferenceWindow, WindowScheduler


@dataclass(frozen=True)
class StreamStepResult:
    """Output of ingesting one sequential event through buffering, validation, and windowing."""

    event: MeasurementEvent
    timestamp_assessment: TimestampAssessment
    buffer_events: dict[str, dict[str, Any]]
    window: InferenceWindow
    validation: ValidationOutcome


class StreamProcessor:
    """Stateful sequential processor decoupling buffering/synchronization from inference."""

    def __init__(
        self,
        *,
        required_modality: str,
        electrical_features: list[str],
        thermal_features: list[str],
        buffer_capacity: int = 256,
        expected_interval_seconds: float = 900.0,
        alignment_tolerance_seconds: float = 900.0,
        min_history: int = 1,
        reject_conflicting_duplicates: bool = True,
    ) -> None:
        self.required_modality = required_modality
        self.electrical_features = list(electrical_features)
        self.thermal_features = list(thermal_features)
        self.required_features = (
            self.electrical_features
            if required_modality == "electrical_only"
            else self.thermal_features
            if required_modality == "thermal_only"
            else self.electrical_features + self.thermal_features
        )
        self.electrical_buffer = MeasurementRingBuffer(
            "electrical",
            capacity=buffer_capacity,
            expected_interval_seconds=expected_interval_seconds,
            max_stale_seconds=alignment_tolerance_seconds,
        )
        self.thermal_buffer = MeasurementRingBuffer(
            "thermal",
            capacity=buffer_capacity,
            expected_interval_seconds=expected_interval_seconds,
            max_stale_seconds=alignment_tolerance_seconds,
        )
        self.timestamp_manager = RuntimeTimestampManager(nominal_interval_seconds=expected_interval_seconds)
        self.input_validator = RuntimeInputValidator(reject_conflicting_duplicates=reject_conflicting_duplicates)
        self.window_scheduler = WindowScheduler(
            required_modality=required_modality,
            electrical_features=self.electrical_features,
            thermal_features=self.thermal_features,
            min_history=min_history,
            alignment_tolerance_seconds=alignment_tolerance_seconds,
        )

    def reset(self) -> None:
        self.electrical_buffer.reset()
        self.thermal_buffer.reset()
        self.timestamp_manager.reset()
        self.window_scheduler.reset()

    def process_event(
        self,
        event: MeasurementEvent,
        *,
        playback_speed: float = 1.0,
        fast_mode: bool = True,
    ) -> StreamStepResult:
        """Ingest one MeasurementEvent into modality buffers and schedule an inference window."""
        ts_assess = self.timestamp_manager.process(
            event.source_timestamp, playback_speed=playback_speed, fast_mode=fast_mode
        )
        buf_events: dict[str, dict[str, Any]] = {}
        sample_id = str(event.metadata.get("sample_id", f"evt_{event.event_index}"))

        if event.modality in {"electrical", "paired"}:
            el_vals = {c: event.measurements[c] for c in self.electrical_features if c in event.measurements}
            buf_events["electrical"] = self.electrical_buffer.append(
                event.source_timestamp, el_vals, quality_flags=event.quality_flags, sample_id=sample_id
            )
        if event.modality in {"thermal", "paired"}:
            th_vals = {c: event.measurements[c] for c in self.thermal_features if c in event.measurements}
            buf_events["thermal"] = self.thermal_buffer.append(
                event.source_timestamp, th_vals, quality_flags=event.quality_flags, sample_id=sample_id
            )

        window = self.window_scheduler.build_window(
            window_id=f"win_{sample_id}_{event.event_index}",
            reference_timestamp=event.source_timestamp,
            electrical_buffer=self.electrical_buffer,
            thermal_buffer=self.thermal_buffer,
        )
        if not window.is_valid:
            val_outcome = ValidationOutcome(
                is_valid=False,
                data_quality_status=window.rejection_status or "invalid",
                conflicting_duplicate=bool(event.quality_flags.get("conflicting_duplicate_timestamp_flag", False)),
                reason=window.rejection_reason or "Window rejected",
            )
        else:
            val_outcome = self.input_validator.validate_features(
                window.feature_values, self.required_features, quality_flags=window.quality_flags
            )
        return StreamStepResult(
            event=event,
            timestamp_assessment=ts_assess,
            buffer_events=buf_events,
            window=window,
            validation=val_outcome,
        )
