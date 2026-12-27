"""Authoritative single-controller runtime orchestrating sequential replay-to-alert execution."""
from __future__ import annotations

from datetime import datetime, timezone
import logging
from pathlib import Path
import threading
import time
from typing import Any
import uuid

from src.acquisition.stream_interface import MeasurementEvent, PairedRecordingStreamSource
from src.monitoring.alarm_manager import AlarmManager
from src.monitoring.database import MonitoringDatabase
from src.monitoring.event_manager import EventManager
from src.runtime.inference_engine import RuntimeInferenceEngine
from src.runtime.model_loader import ModelLoadError, load_runtime_model
from src.runtime.performance_monitor import RuntimePerformanceMonitor, StepTiming
from src.runtime.prediction_manager import ManagedPrediction, PredictionManager
from src.runtime.stream_processor import StreamProcessor
from src.runtime.temporal_smoother import TemporalPredictionSmoother

logger = logging.getLogger(__name__)


class ReplayController:
    """Thread-safe sequential replay controller preventing duplicate sessions and reruns."""

    def __init__(
        self,
        *,
        db_path: str | Path = "data/monitoring.db",
        alarm_rules_path: str | Path = "configs/alarm_rules.yaml",
        root: str | Path = ".",
    ) -> None:
        self.root = Path(root)
        self.db = MonitoringDatabase(db_path)
        self.alarm_rules_path = Path(alarm_rules_path)
        self.alarm_manager = AlarmManager(self.alarm_rules_path)
        self.perf = RuntimePerformanceMonitor()
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._stop_flag = threading.Event()
        self._pause_flag = threading.Event()

        self.session_id: str | None = None
        self.state: str = "IDLE"  # IDLE, RUNNING, PAUSED, STOPPED, COMPLETED, ERROR
        self.recording_path: str | None = None
        self.playback_speed: float = 1.0
        self.fast_mode: bool = True
        self.cursor: int = 0
        self.total_records: int = 0
        self.records_processed: int = 0
        self.predictions_generated: int = 0
        self.rejected_windows: int = 0
        self.alerts_generated: int = 0
        self.last_error: str | None = None

        self.source: PairedRecordingStreamSource | None = None
        self.bundle = None
        self.stream: StreamProcessor | None = None
        self.pred_manager: PredictionManager | None = None
        self.latest_event: MeasurementEvent | None = None
        self.latest_prediction: ManagedPrediction | None = None
        self.recent_events: list[dict[str, Any]] = []

    def _finalize_thread(self) -> None:
        self._stop_flag.set()
        self._pause_flag.clear()
        if self._thread is not None and self._thread.is_alive() and threading.current_thread() != self._thread:
            self._thread.join(timeout=2.0)
        self._thread = None

    def start(
        self,
        recording_path: str | Path = "data/processed/distributed_transformer_paired.csv",
        *,
        model_id: str = "thermal_only__logistic_regression__seed42",
        start_time: str | None = None,
        end_time: str | None = None,
        max_records: int | None = None,
        playback_speed: float = 1.0,
        fast_mode: bool = True,
        abstain_on_ood: bool = False,
        background: bool = False,
        transformer_id: str = "TX_PRIMARY_01",
    ) -> dict[str, Any]:
        """Initialize a new reproducible replay session without clearing historical DB records."""
        with self._lock:
            if self.state == "RUNNING" and self._thread is not None and self._thread.is_alive():
                return self.status()
            self._finalize_thread()
            self._stop_flag.clear()
            self._pause_flag.clear()
            self.last_error = None

            try:
                self.source = PairedRecordingStreamSource(
                    recording_path,
                    transformer_id=transformer_id,
                    start_time=start_time,
                    end_time=end_time,
                    max_records=max_records,
                )
                self.bundle = load_runtime_model(model_id, root=self.root, fit_ood=True)
            except (FileNotFoundError, ValueError, ModelLoadError) as exc:
                self.state = "ERROR"
                self.last_error = str(exc)
                self.perf.record_error()
                logger.error("Failed starting replay session: %s", exc)
                raise

            manifest_el = [c for c in self.bundle.feature_list if not c.startswith("Overview:")]
            manifest_th = [c for c in self.bundle.feature_list if c.startswith("Overview:")]
            self.stream = StreamProcessor(
                required_modality=self.bundle.input_modality,
                electrical_features=manifest_el,
                thermal_features=manifest_th,
            )
            smooth_cfg = self.alarm_manager.config.get("smoothing", {})
            smoother = TemporalPredictionSmoother(
                method=str(smooth_cfg.get("method", "consecutive_abnormal")),
                window_size=int(smooth_cfg.get("window_size", 3)),
                persistence_count=int(smooth_cfg.get("persistence_count", 2)),
                ema_alpha=float(smooth_cfg.get("ema_alpha", 0.5)),
                ema_threshold=float(smooth_cfg.get("ema_threshold", 0.5)),
            )
            engine = RuntimeInferenceEngine(self.bundle, abstain_on_ood=abstain_on_ood)
            self.pred_manager = PredictionManager(engine, smoother, include_local_explanations=True)
            self.alarm_manager.reset()
            self.perf.reset()

            self.session_id = f"sess_{uuid.uuid4().hex[:12]}"
            self.recording_path = str(recording_path)
            self.playback_speed = float(playback_speed)
            self.fast_mode = bool(fast_mode)
            self.cursor = 0
            self.total_records = self.source.total_events()
            self.records_processed = 0
            self.predictions_generated = 0
            self.rejected_windows = 0
            self.alerts_generated = 0
            self.latest_event = None
            self.latest_prediction = None
            self.recent_events = []
            self.state = "RUNNING"

            self.db.create_session(
                session_id=self.session_id,
                recording_id=Path(recording_path).name,
                dataset_version=str(self.bundle.metadata.get("dataset_version", "unknown")),
                model_version=self.bundle.model_version,
                start_time=datetime.now(timezone.utc).isoformat(),
                playback_speed=self.playback_speed,
                session_status="RUNNING",
            )
            self.db.insert_system_event(
                EventManager.make_system_event(
                    self.session_id,
                    "SESSION_STARTED",
                    f"Started recorded-data replay on {Path(recording_path).name} ({self.total_records} rows)",
                )
            )

            if background:
                self._thread = threading.Thread(target=self._run_loop, daemon=True)
                self._thread.start()
            return self.status()

    def _run_loop(self) -> None:
        while not self._stop_flag.is_set():
            if self._pause_flag.is_set():
                time.sleep(0.05)
                continue
            done = self.step_forward(1)
            if done.get("completed"):
                break
            sleep_s = float(done.get("suggested_sleep_seconds", 0.0))
            if sleep_s > 0.0 and not self._stop_flag.is_set():
                time.sleep(sleep_s)

    def step_forward(self, count: int = 1) -> dict[str, Any]:
        """Process up to `count` sequential events synchronously."""
        with self._lock:
            if self.source is None or self.stream is None or self.pred_manager is None or self.session_id is None:
                raise RuntimeError("Replay session has not been started")
            if self.state in {"STOPPED", "ERROR"}:
                return {"completed": True, "state": self.state, "processed_in_call": 0}

            self.perf.start_run()
            processed_now = 0
            last_sleep = 0.0

            for _ in range(max(1, count)):
                if self.cursor >= self.total_records:
                    self._mark_completed()
                    return {"completed": True, "state": self.state, "processed_in_call": processed_now}

                t0 = time.perf_counter_ns()
                try:
                    t_read0 = time.perf_counter_ns()
                    event = self.source.event_at(self.cursor)
                    read_ms = (time.perf_counter_ns() - t_read0) / 1e6

                    t_buf0 = time.perf_counter_ns()
                    step = self.stream.process_event(
                        event, playback_speed=self.playback_speed, fast_mode=self.fast_mode
                    )
                    buf_ms = (time.perf_counter_ns() - t_buf0) / 1e6
                    last_sleep = step.timestamp_assessment.suggested_sleep_seconds

                    pred = self.pred_manager.predict_step(
                        session_id=self.session_id,
                        window=step.window,
                        validation=step.validation,
                    )
                    inf = pred.inference
                    if inf.prediction_available:
                        self.predictions_generated += 1
                    else:
                        self.rejected_windows += 1

                    t_alrt0 = time.perf_counter_ns()
                    op_state, created_alerts, recovered_alerts = self.alarm_manager.evaluate(
                        step=step, prediction=pred
                    )
                    alert_ms = (time.perf_counter_ns() - t_alrt0) / 1e6
                    self.alerts_generated += len(created_alerts)

                    t_db0 = time.perf_counter_ns()
                    sensor_evts = EventManager.extract_sensor_events(self.session_id, step)
                    self.db.record_step_batch(
                        pred=pred,
                        alerts=created_alerts + recovered_alerts,
                        sensor_events=sensor_evts,
                        snapshot_id=f"snap_{uuid.uuid4().hex[:12]}",
                        measurements={
                            k: v for k, v in event.measurements.items()
                            if k in set(self.bundle.feature_list) | {"CurrentVoltage:VL1", "CurrentVoltage:IL1", "TotalPower:KW", "PowerFactor:Avg_PF"}
                        },
                        current_status=op_state,
                    )
                    db_ms = (time.perf_counter_ns() - t_db0) / 1e6

                    self.cursor += 1
                    self.records_processed += 1
                    processed_now += 1
                    self.latest_event = event
                    self.latest_prediction = pred
                    self.recent_events.append(
                        {
                            "source_timestamp": pred.source_timestamp,
                            "measurements": event.measurements,
                            "raw_prediction": pred.smoothing.raw_prediction,
                            "smoothed_prediction": pred.smoothing.smoothed_prediction,
                            "reliability_status": inf.reliability_status,
                            "operational_state": op_state,
                            "data_quality_status": inf.data_quality_status,
                        }
                    )
                    if len(self.recent_events) > 500:
                        self.recent_events = self.recent_events[-500:]

                    e2e_ms = (time.perf_counter_ns() - t0) / 1e6
                    self.perf.record(
                        StepTiming(
                            data_read_ms=read_ms,
                            buffer_window_ms=buf_ms,
                            preprocessing_ms=inf.preprocessing_latency_ms,
                            inference_ms=inf.inference_latency_ms,
                            postprocessing_ms=inf.postprocessing_latency_ms,
                            alert_ms=alert_ms,
                            db_write_ms=db_ms,
                            end_to_end_ms=e2e_ms,
                        )
                    )
                except Exception as exc:
                    self.perf.record_error()
                    self.last_error = str(exc)
                    self.state = "ERROR"
                    self.db.insert_system_event(
                        EventManager.make_system_event(self.session_id, "PROCESSING_ERROR", str(exc))
                    )
                    logger.exception("Replay step failed at cursor=%d", self.cursor)
                    raise

            self.db.update_session(
                session_id=self.session_id,
                records_processed=self.records_processed,
                windows_generated=self.stream.window_scheduler.windows_generated,
                predictions_generated=self.predictions_generated,
                alerts_generated=self.alerts_generated,
                session_status=self.state,
            )
            if self.cursor >= self.total_records:
                self._mark_completed()
                return {"completed": True, "state": self.state, "processed_in_call": processed_now, "suggested_sleep_seconds": 0.0}
            return {"completed": False, "state": self.state, "processed_in_call": processed_now, "suggested_sleep_seconds": last_sleep}

    def step_backward(self, count: int = 1) -> dict[str, Any]:
        """Safely step backward by rewinding this session's state and replaying cleanly to cursor - count."""
        with self._lock:
            if self.source is None or self.stream is None or self.pred_manager is None or self.session_id is None:
                raise RuntimeError("Replay session has not been started")
            target_cursor = max(0, self.cursor - max(1, count))
            self.db.clear_session_artifacts(self.session_id)
            self.stream.reset()
            self.pred_manager.reset()
            self.alarm_manager.reset()
            self.cursor = 0
            self.records_processed = 0
            self.predictions_generated = 0
            self.rejected_windows = 0
            self.alerts_generated = 0
            self.recent_events.clear()
            self.latest_event = None
            self.latest_prediction = None
            if target_cursor > 0:
                self.step_forward(target_cursor)
            else:
                self.db.update_session(
                    session_id=self.session_id,
                    records_processed=0,
                    windows_generated=0,
                    predictions_generated=0,
                    alerts_generated=0,
                    session_status=self.state,
                )
            return self.status()

    def run_all(self) -> dict[str, Any]:
        """Process all remaining records sequentially in fast batch loop."""
        with self._lock:
            if self.total_records > self.cursor:
                self.step_forward(self.total_records - self.cursor)
            else:
                self._mark_completed()
            return self.status()

    def _mark_completed(self) -> None:
        self.state = "COMPLETED"
        if self.session_id and self.stream:
            self.db.update_session(
                session_id=self.session_id,
                records_processed=self.records_processed,
                windows_generated=self.stream.window_scheduler.windows_generated,
                predictions_generated=self.predictions_generated,
                alerts_generated=self.alerts_generated,
                session_status="COMPLETED",
                end_time=datetime.now(timezone.utc).isoformat(),
            )
            self.db.insert_system_event(
                EventManager.make_system_event(
                    self.session_id,
                    "SESSION_COMPLETED",
                    f"Completed replay of {self.records_processed} records",
                )
            )

    def pause(self) -> dict[str, Any]:
        with self._lock:
            if self.state == "RUNNING":
                self._pause_flag.set()
                self.state = "PAUSED"
                if self.session_id and self.stream:
                    self.db.update_session(
                        session_id=self.session_id,
                        records_processed=self.records_processed,
                        windows_generated=self.stream.window_scheduler.windows_generated,
                        predictions_generated=self.predictions_generated,
                        alerts_generated=self.alerts_generated,
                        session_status="PAUSED",
                    )
                    self.db.insert_system_event(
                        EventManager.make_system_event(self.session_id, "SESSION_PAUSED", "Replay paused")
                    )
            return self.status()

    def resume(self) -> dict[str, Any]:
        with self._lock:
            if self.state == "PAUSED":
                self._pause_flag.clear()
                self.state = "RUNNING"
                if self.session_id:
                    self.db.insert_system_event(
                        EventManager.make_system_event(self.session_id, "SESSION_RESUMED", "Replay resumed")
                    )
            return self.status()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            self._finalize_thread()
            if self.state in {"RUNNING", "PAUSED"}:
                self.state = "STOPPED"
                if self.session_id and self.stream:
                    self.db.update_session(
                        session_id=self.session_id,
                        records_processed=self.records_processed,
                        windows_generated=self.stream.window_scheduler.windows_generated,
                        predictions_generated=self.predictions_generated,
                        alerts_generated=self.alerts_generated,
                        session_status="STOPPED",
                        end_time=datetime.now(timezone.utc).isoformat(),
                    )
                    self.db.insert_system_event(
                        EventManager.make_system_event(self.session_id, "SESSION_STOPPED", "Replay stopped")
                    )
            return self.status()

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self._finalize_thread()
            if self.stream:
                self.stream.reset()
            if self.pred_manager:
                self.pred_manager.reset()
            self.alarm_manager.reset()
            self.perf.reset()
            self.cursor = 0
            self.records_processed = 0
            self.predictions_generated = 0
            self.rejected_windows = 0
            self.alerts_generated = 0
            self.latest_event = None
            self.latest_prediction = None
            self.recent_events.clear()
            self.state = "IDLE" if self.source is None else "PAUSED"
            return self.status()

    def status(self) -> dict[str, Any]:
        with self._lock:
            progress = (self.cursor / self.total_records) if self.total_records > 0 else 0.0
            return {
                "mode": "RECORDED_DATA_REPLAY — NOT A PHYSICAL SENSOR CONNECTION",
                "session_id": self.session_id,
                "state": self.state,
                "recording_path": self.recording_path,
                "model_version": self.bundle.model_version if self.bundle else None,
                "playback_speed": self.playback_speed,
                "fast_mode": self.fast_mode,
                "cursor": self.cursor,
                "total_records": self.total_records,
                "progress_fraction": float(progress),
                "records_processed": self.records_processed,
                "windows_generated": self.stream.window_scheduler.windows_generated if self.stream else 0,
                "windows_rejected": self.rejected_windows,
                "predictions_generated": self.predictions_generated,
                "alerts_generated": self.alerts_generated,
                "active_alerts": len(self.alarm_manager.active_alerts),
                "operational_state": self.alarm_manager.current_state,
                "source_timestamp": self.latest_event.source_timestamp.isoformat() if self.latest_event else None,
                "processing_timestamp": self.latest_prediction.processing_timestamp if self.latest_prediction else None,
                "last_error": self.last_error,
            }

    def close(self) -> None:
        self.stop()
        self.db.close()


_SHARED_LOCK = threading.Lock()
_SHARED_CONTROLLER: ReplayController | None = None


def get_shared_controller(
    *,
    db_path: str | Path = "data/monitoring.db",
    root: str | Path = ".",
) -> ReplayController:
    """Return one authoritative controller shared by the dashboard and API."""
    global _SHARED_CONTROLLER
    with _SHARED_LOCK:
        if _SHARED_CONTROLLER is None:
            _SHARED_CONTROLLER = ReplayController(db_path=db_path, root=root)
        return _SHARED_CONTROLLER
