"""SQLite persistence layer for replay sessions, predictions, alerts, and events."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Any

from src.monitoring.alarm_manager import AlertRecord
from src.monitoring.event_manager import SensorEventRecord, SystemEventRecord
from src.runtime.prediction_manager import ManagedPrediction


SCHEMA_VERSION = 2


class MonitoringDatabase:
    """Thread-safe SQLite repository with explicit schema versioning and indexed queries."""

    def __init__(self, db_path: str | Path = "data/monitoring.db") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS replay_sessions (
                    session_id TEXT PRIMARY KEY,
                    recording_id TEXT NOT NULL,
                    dataset_version TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    start_time TEXT NOT NULL,
                    end_time TEXT,
                    playback_speed REAL NOT NULL,
                    records_processed INTEGER NOT NULL DEFAULT 0,
                    windows_generated INTEGER NOT NULL DEFAULT 0,
                    predictions_generated INTEGER NOT NULL DEFAULT 0,
                    alerts_generated INTEGER NOT NULL DEFAULT 0,
                    session_status TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS predictions (
                    prediction_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    source_timestamp TEXT NOT NULL,
                    processing_timestamp TEXT NOT NULL,
                    raw_prediction INTEGER,
                    smoothed_prediction INTEGER,
                    class_probabilities TEXT,
                    uncertainty REAL,
                    reliability_status TEXT NOT NULL,
                    data_quality_status TEXT NOT NULL,
                    inference_latency REAL NOT NULL,
                    model_version TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_predictions_session_ts ON predictions(session_id, source_timestamp);
                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    source_timestamp TEXT NOT NULL,
                    processing_timestamp TEXT NOT NULL,
                    alert_category TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    triggering_rule TEXT NOT NULL,
                    condition TEXT NOT NULL,
                    alert_message TEXT NOT NULL,
                    supporting_values TEXT,
                    model_version TEXT,
                    reliability_status TEXT,
                    acknowledgement_status TEXT NOT NULL,
                    resolution_status TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_alerts_session_ts ON alerts(session_id, source_timestamp);
                CREATE TABLE IF NOT EXISTS sensor_events (
                    event_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    sensor_name TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    event_description TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_sensor_events_session_ts ON sensor_events(session_id, timestamp);
                CREATE TABLE IF NOT EXISTS system_events (
                    event_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    event_message TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS replay_snapshots (
                    snapshot_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    source_timestamp TEXT NOT NULL,
                    current_measurements TEXT NOT NULL,
                    current_status TEXT NOT NULL,
                    latest_prediction TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_snapshots_session_ts ON replay_snapshots(session_id, source_timestamp);
                CREATE TABLE IF NOT EXISTS hardware_measurements (
                    record_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    sensor_id TEXT NOT NULL,
                    channel_name TEXT NOT NULL,
                    measurement_timestamp TEXT NOT NULL,
                    reception_timestamp TEXT NOT NULL,
                    value REAL,
                    unit TEXT NOT NULL,
                    calibration_status TEXT NOT NULL,
                    data_quality_status TEXT NOT NULL,
                    sequence_number INTEGER NOT NULL,
                    acquisition_source TEXT NOT NULL,
                    operating_mode TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_hw_meas_session_ts ON hardware_measurements(session_id, measurement_timestamp);
                CREATE TABLE IF NOT EXISTS hardware_health_events (
                    event_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    details TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_hw_health_session_ts ON hardware_health_events(session_id, timestamp);
                """
            )
            self._conn.execute(
                "INSERT OR IGNORE INTO schema_migrations(version, applied_at) VALUES (?, datetime('now'))",
                (SCHEMA_VERSION,),
            )

    def close(self) -> None:
        self._conn.close()

    def create_session(
        self,
        *,
        session_id: str,
        recording_id: str,
        dataset_version: str,
        model_version: str,
        start_time: str,
        playback_speed: float,
        session_status: str = "RUNNING",
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO replay_sessions(
                    session_id, recording_id, dataset_version, model_version,
                    start_time, playback_speed, session_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, recording_id, dataset_version, model_version, start_time, playback_speed, session_status),
            )

    def update_session(
        self,
        *,
        session_id: str,
        records_processed: int,
        windows_generated: int,
        predictions_generated: int,
        alerts_generated: int,
        session_status: str,
        end_time: str | None = None,
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                UPDATE replay_sessions
                SET records_processed = ?, windows_generated = ?, predictions_generated = ?,
                    alerts_generated = ?, session_status = ?, end_time = COALESCE(?, end_time)
                WHERE session_id = ?
                """,
                (
                    records_processed,
                    windows_generated,
                    predictions_generated,
                    alerts_generated,
                    session_status,
                    end_time,
                    session_id,
                ),
            )

    def insert_prediction(self, pred: ManagedPrediction) -> None:
        inf = pred.inference
        sm = pred.smoothing
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO predictions(
                    prediction_id, session_id, source_timestamp, processing_timestamp,
                    raw_prediction, smoothed_prediction, class_probabilities, uncertainty,
                    reliability_status, data_quality_status, inference_latency, model_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pred.prediction_id,
                    pred.session_id,
                    pred.source_timestamp,
                    pred.processing_timestamp,
                    sm.raw_prediction,
                    sm.smoothed_prediction,
                    json.dumps(inf.class_probabilities) if inf.class_probabilities is not None else None,
                    inf.predictive_entropy,
                    inf.reliability_status,
                    inf.data_quality_status,
                    inf.inference_latency_ms,
                    inf.model_version,
                ),
            )

    def upsert_alert(self, alert: AlertRecord) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO alerts(
                    alert_id, session_id, source_timestamp, processing_timestamp,
                    alert_category, severity, triggering_rule, condition, alert_message,
                    supporting_values, model_version, reliability_status,
                    acknowledgement_status, resolution_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(alert_id) DO UPDATE SET
                    acknowledgement_status = excluded.acknowledgement_status,
                    resolution_status = excluded.resolution_status
                """,
                (
                    alert.alert_id,
                    alert.session_id,
                    alert.source_timestamp,
                    alert.processing_timestamp,
                    alert.alert_category,
                    alert.severity,
                    alert.triggering_rule,
                    alert.condition,
                    alert.alert_message,
                    json.dumps(alert.supporting_values, default=str),
                    alert.model_version,
                    alert.reliability_status,
                    alert.acknowledgement_status,
                    alert.resolution_status,
                ),
            )

    def insert_sensor_events(self, events: list[SensorEventRecord]) -> None:
        if not events:
            return
        with self._conn:
            self._conn.executemany(
                """
                INSERT INTO sensor_events(event_id, session_id, timestamp, sensor_name, event_type, event_description)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [(e.event_id, e.session_id, e.timestamp, e.sensor_name, e.event_type, e.event_description) for e in events],
            )

    def insert_system_event(self, event: SystemEventRecord) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO system_events(event_id, session_id, timestamp, event_type, event_message)
                VALUES (?, ?, ?, ?, ?)
                """,
                (event.event_id, event.session_id, event.timestamp, event.event_type, event.event_message),
            )

    def insert_snapshot(
        self,
        *,
        snapshot_id: str,
        session_id: str,
        source_timestamp: str,
        measurements: dict[str, Any],
        current_status: str,
        latest_prediction: dict[str, Any] | None,
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO replay_snapshots(
                    snapshot_id, session_id, source_timestamp, current_measurements,
                    current_status, latest_prediction
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot_id,
                    session_id,
                    source_timestamp,
                    json.dumps(measurements, default=str),
                    current_status,
                    json.dumps(latest_prediction, default=str) if latest_prediction is not None else None,
                ),
            )

    def record_step_batch(
        self,
        *,
        pred: ManagedPrediction,
        alerts: list[AlertRecord],
        sensor_events: list[SensorEventRecord],
        snapshot_id: str,
        measurements: dict[str, Any],
        current_status: str,
    ) -> None:
        """Persist prediction, alerts, sensor events, and snapshot in one atomic SQLite transaction."""
        inf = pred.inference
        sm = pred.smoothing
        latest_p = {
            "prediction_id": pred.prediction_id,
            "raw_prediction": sm.raw_prediction,
            "smoothed_prediction": sm.smoothed_prediction,
            "reliability_status": inf.reliability_status,
            "class_probabilities": inf.class_probabilities,
        }
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO predictions(
                    prediction_id, session_id, source_timestamp, processing_timestamp,
                    raw_prediction, smoothed_prediction, class_probabilities, uncertainty,
                    reliability_status, data_quality_status, inference_latency, model_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pred.prediction_id,
                    pred.session_id,
                    pred.source_timestamp,
                    pred.processing_timestamp,
                    sm.raw_prediction,
                    sm.smoothed_prediction,
                    json.dumps(inf.class_probabilities) if inf.class_probabilities is not None else None,
                    inf.predictive_entropy,
                    inf.reliability_status,
                    inf.data_quality_status,
                    inf.inference_latency_ms,
                    inf.model_version,
                ),
            )
            for alert in alerts:
                self._conn.execute(
                    """
                    INSERT INTO alerts(
                        alert_id, session_id, source_timestamp, processing_timestamp,
                        alert_category, severity, triggering_rule, condition, alert_message,
                        supporting_values, model_version, reliability_status,
                        acknowledgement_status, resolution_status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(alert_id) DO UPDATE SET
                        acknowledgement_status = excluded.acknowledgement_status,
                        resolution_status = excluded.resolution_status
                    """,
                    (
                        alert.alert_id,
                        alert.session_id,
                        alert.source_timestamp,
                        alert.processing_timestamp,
                        alert.alert_category,
                        alert.severity,
                        alert.triggering_rule,
                        alert.condition,
                        alert.alert_message,
                        json.dumps(alert.supporting_values, default=str),
                        alert.model_version,
                        alert.reliability_status,
                        alert.acknowledgement_status,
                        alert.resolution_status,
                    ),
                )
            if sensor_events:
                self._conn.executemany(
                    """
                    INSERT INTO sensor_events(event_id, session_id, timestamp, sensor_name, event_type, event_description)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [(e.event_id, e.session_id, e.timestamp, e.sensor_name, e.event_type, e.event_description) for e in sensor_events],
                )
            self._conn.execute(
                """
                INSERT INTO replay_snapshots(
                    snapshot_id, session_id, source_timestamp, current_measurements,
                    current_status, latest_prediction
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot_id,
                    pred.session_id,
                    pred.source_timestamp,
                    json.dumps(measurements, default=str),
                    current_status,
                    json.dumps(latest_p, default=str),
                ),
            )

    def prune_diagnostic_records(self, *, keep_latest_snapshots: int = 5000, keep_latest_sensor_events: int = 5000) -> dict[str, int]:
        """Bound high-volume snapshot/sensor-event growth while NEVER deleting alerts."""
        with self._conn:
            c1 = self._conn.execute(
                """
                DELETE FROM replay_snapshots
                WHERE snapshot_id NOT IN (
                    SELECT snapshot_id FROM replay_snapshots ORDER BY source_timestamp DESC LIMIT ?
                )
                """,
                (keep_latest_snapshots,),
            ).rowcount
            c2 = self._conn.execute(
                """
                DELETE FROM sensor_events
                WHERE event_id NOT IN (
                    SELECT event_id FROM sensor_events ORDER BY timestamp DESC LIMIT ?
                )
                """,
                (keep_latest_sensor_events,),
            ).rowcount
        return {"deleted_snapshots": int(c1), "deleted_sensor_events": int(c2)}

    def insert_hardware_measurements(self, rows: list[tuple[Any, ...]]) -> None:
        if not rows:
            return
        with self._conn:
            self._conn.executemany(
                """
                INSERT INTO hardware_measurements(
                    record_id, session_id, device_id, sensor_id, channel_name,
                    measurement_timestamp, reception_timestamp, value, unit,
                    calibration_status, data_quality_status, sequence_number,
                    acquisition_source, operating_mode
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def insert_hardware_health_event(
        self, *, event_id: str, session_id: str, device_id: str, timestamp: str, event_type: str, details: dict[str, Any]
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO hardware_health_events(event_id, session_id, device_id, timestamp, event_type, details)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (event_id, session_id, device_id, timestamp, event_type, json.dumps(details, default=str)),
            )

    def get_hardware_measurements(self, *, session_id: str | None = None, limit: int = 500) -> list[dict[str, Any]]:
        if session_id:
            return self.query(
                "SELECT * FROM hardware_measurements WHERE session_id = ? ORDER BY sequence_number DESC LIMIT ?",
                (session_id, limit),
            )
        return self.query("SELECT * FROM hardware_measurements ORDER BY reception_timestamp DESC LIMIT ?", (limit,))

    def get_hardware_health_events(self, *, session_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        if session_id:
            return self.query(
                "SELECT * FROM hardware_health_events WHERE session_id = ? ORDER BY timestamp DESC LIMIT ?",
                (session_id, limit),
            )
        return self.query("SELECT * FROM hardware_health_events ORDER BY timestamp DESC LIMIT ?", (limit,))

    def clear_session_artifacts(self, session_id: str) -> None:
        """Remove rows for a single rewound session without touching other sessions."""
        with self._conn:
            for table in ("predictions", "alerts", "sensor_events", "replay_snapshots"):
                self._conn.execute(f"DELETE FROM {table} WHERE session_id = ?", (session_id,))

    def query(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        cur = self._conn.execute(sql, params)
        return [dict(row) for row in cur.fetchall()]

    def get_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        return self.query("SELECT * FROM replay_sessions ORDER BY start_time DESC LIMIT ?", (limit,))

    def get_predictions(self, *, session_id: str | None = None, limit: int = 500) -> list[dict[str, Any]]:
        if session_id:
            return self.query(
                "SELECT * FROM predictions WHERE session_id = ? ORDER BY source_timestamp DESC LIMIT ?",
                (session_id, limit),
            )
        return self.query("SELECT * FROM predictions ORDER BY processing_timestamp DESC LIMIT ?", (limit,))

    def get_alerts(self, *, session_id: str | None = None, active_only: bool = False, limit: int = 500) -> list[dict[str, Any]]:
        clauses = []
        params: list[Any] = []
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        if active_only:
            clauses.append("resolution_status = 'active'")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        return self.query(f"SELECT * FROM alerts {where} ORDER BY source_timestamp DESC LIMIT ?", tuple(params))

    def update_alert_status(
        self,
        alert_id: str,
        *,
        acknowledgement_status: str | None = None,
        resolution_status: str | None = None,
    ) -> dict[str, Any] | None:
        rows = self.query("SELECT * FROM alerts WHERE alert_id = ? LIMIT 1", (alert_id,))
        if not rows:
            return None
        current = rows[0]
        new_ack = acknowledgement_status or current["acknowledgement_status"]
        new_res = resolution_status or current["resolution_status"]
        with self._conn:
            self._conn.execute(
                "UPDATE alerts SET acknowledgement_status = ?, resolution_status = ? WHERE alert_id = ?",
                (new_ack, new_res, alert_id),
            )
        updated = self.query("SELECT * FROM alerts WHERE alert_id = ? LIMIT 1", (alert_id,))
        return updated[0] if updated else None

    def get_sensor_events(self, *, session_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        if session_id:
            return self.query(
                "SELECT * FROM sensor_events WHERE session_id = ? ORDER BY timestamp DESC LIMIT ?",
                (session_id, limit),
            )
        return self.query("SELECT * FROM sensor_events ORDER BY timestamp DESC LIMIT ?", (limit,))

    def get_system_events(self, *, session_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        if session_id:
            return self.query(
                "SELECT * FROM system_events WHERE session_id = ? ORDER BY timestamp DESC LIMIT ?",
                (session_id, limit),
            )
        return self.query("SELECT * FROM system_events ORDER BY timestamp DESC LIMIT ?", (limit,))

    def get_recent_snapshots(self, *, session_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        if session_id:
            return self.query(
                "SELECT * FROM replay_snapshots WHERE session_id = ? ORDER BY source_timestamp DESC LIMIT ?",
                (session_id, limit),
            )
        return self.query("SELECT * FROM replay_snapshots ORDER BY source_timestamp DESC LIMIT ?", (limit,))
