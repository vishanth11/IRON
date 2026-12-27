"""Hardware-independent stream acquisition abstraction for replay and future Phase 7 sources."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from src.acquisition.file_loader import load_dataset


@dataclass(frozen=True)
class MeasurementEvent:
    """Common schema for sequential monitoring observations across replay and future devices."""

    event_index: int
    source_timestamp: pd.Timestamp
    processing_timestamp: datetime
    modality: str  # "electrical", "thermal", or "paired"
    source_name: str
    transformer_id: str
    measurements: dict[str, float]
    quality_flags: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class StreamSource(ABC):
    """Abstract sequential measurement stream."""

    @abstractmethod
    def __iter__(self) -> Iterator[MeasurementEvent]:
        """Yield MeasurementEvent objects in chronological playback order."""

    @abstractmethod
    def total_events(self) -> int:
        """Return total known events for bounded replay sources."""


class PairedRecordingStreamSource(StreamSource):
    """Sequential event stream backed by a validated paired CSV or Parquet recording."""

    def __init__(
        self,
        recording_path: str | Path,
        *,
        timestamp_column: str = "DeviceTimeStamp",
        transformer_id: str = "TX_PRIMARY_01",
        start_time: str | None = None,
        end_time: str | None = None,
        max_records: int | None = None,
    ) -> None:
        self.recording_path = Path(recording_path)
        if not self.recording_path.is_file():
            raise FileNotFoundError(f"Recording not found: {self.recording_path}")
        frame = load_dataset(self.recording_path)
        if timestamp_column not in frame.columns:
            raise ValueError(f"Timestamp column '{timestamp_column}' missing in {self.recording_path}")
        frame = frame.copy()
        frame[timestamp_column] = pd.to_datetime(frame[timestamp_column], errors="coerce")
        if frame[timestamp_column].isna().any():
            raise ValueError("Recording contains unparseable timestamps")
        frame = frame.sort_values(timestamp_column).reset_index(drop=True)
        if start_time is not None:
            frame = frame[frame[timestamp_column] >= pd.Timestamp(start_time)]
        if end_time is not None:
            frame = frame[frame[timestamp_column] <= pd.Timestamp(end_time)]
        if max_records is not None and max_records > 0:
            frame = frame.iloc[:max_records]
        self.frame = frame.reset_index(drop=True)
        self.timestamp_column = timestamp_column
        self.transformer_id = transformer_id

        # Identify numeric telemetry channels vs metadata/quality flags
        self._flag_cols = [
            c for c in self.frame.columns
            if c.endswith("_flag") or c in {"quality_eligible", "split", "sample_id", "target_definition", "recorded_oti_alarm_or_trip"}
        ]
        self._measurement_cols = [
            c for c in self.frame.columns
            if c != timestamp_column and c not in self._flag_cols and pd.api.types.is_numeric_dtype(self.frame[c])
        ]

    def total_events(self) -> int:
        return int(len(self.frame))

    def event_at(self, idx: int) -> MeasurementEvent:
        row = self.frame.iloc[idx]
        measurements = {
            col: (float("nan") if pd.isna(row[col]) else float(row[col]))
            for col in self._measurement_cols
        }
        q_flags = {col: row[col] for col in self._flag_cols if col in self.frame.columns}
        meta = {
            "sample_id": str(row["sample_id"]) if "sample_id" in self.frame.columns else f"row_{idx}",
            "split": str(row["split"]) if "split" in self.frame.columns else "unknown",
            "actual_label": int(row["recorded_oti_alarm_or_trip"]) if "recorded_oti_alarm_or_trip" in self.frame.columns and not pd.isna(row["recorded_oti_alarm_or_trip"]) else None,
        }
        return MeasurementEvent(
            event_index=int(idx),
            source_timestamp=pd.Timestamp(row[self.timestamp_column]),
            processing_timestamp=datetime.now(timezone.utc),
            modality="paired",
            source_name=self.recording_path.name,
            transformer_id=self.transformer_id,
            measurements=measurements,
            quality_flags=q_flags,
            metadata=meta,
        )

    def __iter__(self) -> Iterator[MeasurementEvent]:
        for idx in range(len(self.frame)):
            yield self.event_at(idx)


class CSVReplayStreamSource(PairedRecordingStreamSource):
    """Explicit alias for sequential CSV recording replay."""


class ParquetReplayStreamSource(PairedRecordingStreamSource):
    """Explicit alias for sequential Parquet recording replay (requires pyarrow)."""


class SerialStreamSource(StreamSource):
    """Conceptual Phase 7 serial acquisition interface (ESP32 / STM32). Not active in Phase 5."""

    def __init__(self, port: str, baudrate: int = 115200, device_type: str = "ESP32") -> None:
        self.port = port
        self.baudrate = baudrate
        self.device_type = device_type

    def total_events(self) -> int:
        return 0

    def __iter__(self) -> Iterator[MeasurementEvent]:
        raise NotImplementedError("Physical serial acquisition is deferred to Phase 7; use recorded-data replay.")


class MQTTStreamSource(StreamSource):
    """Conceptual Phase 7 MQTT acquisition interface (Raspberry Pi 5 / edge gateway). Not active in Phase 5."""

    def __init__(self, broker: str, topic: str, device_type: str = "RaspberryPi5") -> None:
        self.broker = broker
        self.topic = topic
        self.device_type = device_type

    def total_events(self) -> int:
        return 0

    def __iter__(self) -> Iterator[MeasurementEvent]:
        raise NotImplementedError("Live MQTT acquisition is deferred to Phase 7; use recorded-data replay.")


class HardwareAcquisitionService:
    """Placeholder boundary enforcing no live hardware control or high-voltage access in Phase 5."""

    supported_targets = ("Raspberry Pi 5", "ESP32", "STM32")

    @staticmethod
    def status() -> dict[str, Any]:
        return {
            "mode": "RECORDED_DATA_REPLAY_ONLY",
            "hardware_connected": False,
            "supported_future_targets": list(HardwareAcquisitionService.supported_targets),
            "note": "Physical acquisition belongs to Phase 7; no equipment commands or live connections exist.",
        }
