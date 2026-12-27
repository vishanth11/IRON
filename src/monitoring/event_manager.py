"""Sensor-event and system-event trackers for operational auditing."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import uuid

from src.runtime.stream_processor import StreamStepResult


@dataclass(frozen=True)
class SensorEventRecord:
    event_id: str
    session_id: str
    timestamp: str
    sensor_name: str
    event_type: str
    event_description: str


@dataclass(frozen=True)
class SystemEventRecord:
    event_id: str
    session_id: str
    timestamp: str
    event_type: str
    event_message: str


class EventManager:
    """Produces traceable sensor-quality and runtime lifecycle events."""

    @staticmethod
    def extract_sensor_events(session_id: str, step: StreamStepResult) -> list[SensorEventRecord]:
        events: list[SensorEventRecord] = []
        ts = step.event.source_timestamp.isoformat()
        ta = step.timestamp_assessment
        if ta.is_duplicate:
            events.append(
                SensorEventRecord(
                    event_id=f"sevt_{uuid.uuid4().hex[:12]}",
                    session_id=session_id,
                    timestamp=ts,
                    sensor_name=step.event.source_name,
                    event_type="DUPLICATE_TIMESTAMP",
                    event_description="Repeated source timestamp encountered during sequential replay",
                )
            )
        if ta.is_missing_gap:
            events.append(
                SensorEventRecord(
                    event_id=f"sevt_{uuid.uuid4().hex[:12]}",
                    session_id=session_id,
                    timestamp=ts,
                    sensor_name=step.event.source_name,
                    event_type="MISSING_TIME_GAP",
                    event_description=f"Gap of {ta.interval_seconds:.0f}s exceeded missing-gap threshold",
                )
            )
        if not step.validation.is_valid:
            events.append(
                SensorEventRecord(
                    event_id=f"sevt_{uuid.uuid4().hex[:12]}",
                    session_id=session_id,
                    timestamp=ts,
                    sensor_name=step.event.modality,
                    event_type=step.validation.data_quality_status.upper(),
                    event_description=step.validation.reason,
                )
            )
        return events

    @staticmethod
    def make_system_event(session_id: str, event_type: str, message: str) -> SystemEventRecord:
        return SystemEventRecord(
            event_id=f"sys_{uuid.uuid4().hex[:12]}",
            session_id=session_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            event_type=event_type,
            event_message=message,
        )
