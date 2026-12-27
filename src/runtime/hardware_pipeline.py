"""Unified hardware acquisition pipeline reusing Phase 5/6 inference, alerts, and SQLite."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import uuid

import numpy as np

from src.acquisition.esp32_client import ESP32HardwareSource
from src.acquisition.model_compatibility import check_model_input_compatibility
from src.acquisition.stream_interface import MeasurementEvent
from src.deployment.runtime_factory import create_edge_engine
from src.monitoring.alarm_manager import AlarmManager
from src.monitoring.database import MonitoringDatabase
from src.monitoring.hardware_health import DeviceHealthMonitor


class HardwareAcquisitionPipeline:
    """Processes physical or synthetic test hardware frames through shared reliability & alerts."""

    def __init__(
        self,
        *,
        db_path: str | Path = "data/monitoring.db",
        edge_config: str | Path = "configs/edge_runtime.yaml",
        alarm_rules: str | Path = "configs/alarm_rules.yaml",
        root: str | Path = ".",
        operating_mode: str = "synthetic_test",
    ) -> None:
        self.root = Path(root)
        self.operating_mode = operating_mode  # "real_hardware" or "synthetic_test"
        self.db = MonitoringDatabase(self.root / db_path if not Path(db_path).is_absolute() else db_path)
        self.alarm_manager = AlarmManager(self.root / alarm_rules)
        self.health = DeviceHealthMonitor()
        self.engine = create_edge_engine(edge_config, root=self.root)
        self.meta = self.engine.get_metadata()
        self.session_id = f"hw_{uuid.uuid4().hex[:12]}"
        self.recent_events: list[dict[str, Any]] = []
        self.latest_compatibility: dict[str, Any] | None = None
        self.latest_inference: dict[str, Any] | None = None

        self.db.create_session(
            session_id=self.session_id,
            recording_id=f"hardware_mode:{operating_mode}",
            dataset_version=operating_mode,
            model_version=self.meta["model_version"],
            start_time=datetime.now(timezone.utc).isoformat(),
            playback_speed=1.0,
            session_status="RUNNING",
        )

    def ingest_esp32_frame(self, raw_frame: str, source: ESP32HardwareSource) -> dict[str, Any]:
        event = source.decode_and_convert(raw_frame)
        return self.process_event(event)

    def process_event(self, event: MeasurementEvent) -> dict[str, Any]:
        q = event.quality_flags
        channel_qualities = dict(q.get("channel_qualities", {}))
        cal_statuses = dict(q.get("calibration_statuses", {}))
        units = dict(q.get("units", {}))
        seq_status = dict(q.get("sequence_status", {}))
        seq_num = int(event.metadata.get("sequence_number", event.event_index))
        acq_source = str(q.get("data_source", self.operating_mode))

        health_snap = self.health.update_from_event(event)

        # Compatibility guard: block feeding incompatible bench channels into Kaggle classifier
        comp = check_model_input_compatibility(
            model_version=self.meta["model_version"],
            required_features=self.meta["features"],
            available_channels=list(event.measurements.keys()),
            data_source=acq_source,
        )
        self.latest_compatibility = {
            "compatible": comp.compatible,
            "status": comp.status,
            "missing_features": comp.missing_features,
            "reason": comp.reason,
        }

        ai_result: dict[str, Any]
        if comp.compatible:
            try:
                x = self.engine.validate_input(event.measurements)
                probs = self.engine.predict_proba(x)
                pred_cls = int(np.argmax(probs[0]))
                ai_result = {
                    "prediction_available": True,
                    "predicted_class": pred_cls,
                    "class_probabilities_uncalibrated": {"0": float(probs[0, 0]), "1": float(probs[0, 1])},
                    "reliability_status": "PREDICTION_AVAILABLE",
                }
            except ValueError as exc:
                ai_result = {
                    "prediction_available": False,
                    "predicted_class": None,
                    "reliability_status": "INCOMPLETE_INPUT",
                    "reason": str(exc),
                }
        else:
            ai_result = {
                "prediction_available": False,
                "predicted_class": None,
                "reliability_status": comp.status,
                "reason": comp.reason,
            }
        self.latest_inference = ai_result

        created, recovered = self.alarm_manager.evaluate_hardware_event(
            session_id=self.session_id,
            device_id=event.transformer_id,
            source_timestamp=event.source_timestamp.isoformat(),
            channel_qualities=channel_qualities,
            calibration_statuses=cal_statuses,
            sequence_status=seq_status,
            communication_connected=health_snap["esp32"]["connected"],
            data_stale=health_snap["esp32"]["stale_data"],
        )

        meas_rows = []
        rec_ts = q.get("reception_timestamp_utc", datetime.now(timezone.utc).isoformat())
        for ch, val in event.measurements.items():
            meas_rows.append((
                f"hwm_{uuid.uuid4().hex[:12]}",
                self.session_id,
                event.transformer_id,
                ch,
                ch,
                str(q.get("source_timestamp_raw", event.source_timestamp.isoformat())),
                str(rec_ts),
                None if not np.isfinite(val) else float(val),
                units.get(ch, "unknown"),
                cal_statuses.get(ch, "uncalibrated"),
                channel_qualities.get(ch, "unknown"),
                seq_num,
                acq_source,
                self.operating_mode,
            ))
        self.db.insert_hardware_measurements(meas_rows)
        for al in created + recovered:
            self.db.upsert_alert(al)

        record = {
            "device_id": event.transformer_id,
            "sequence_number": seq_num,
            "source_timestamp": event.source_timestamp.isoformat(),
            "source_timestamp_raw": q.get("source_timestamp_raw"),
            "acquisition_source": acq_source,
            "measurements": event.measurements,
            "units": units,
            "calibration_statuses": cal_statuses,
            "channel_qualities": channel_qualities,
            "compatibility": self.latest_compatibility,
            "ai_result": ai_result,
            "alerts_created": len(created),
        }
        self.recent_events.append(record)
        if len(self.recent_events) > 200:
            self.recent_events = self.recent_events[-200:]
        return record

    def close(self) -> None:
        self.engine.close()
        self.db.close()
