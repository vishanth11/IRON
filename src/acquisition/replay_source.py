"""Recorded-data replay adapter implementing BaseMeasurementSource."""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from src.acquisition.base_source import BaseMeasurementSource, MeasurementMessage
from src.acquisition.stream_interface import PairedRecordingStreamSource


class ReplayMeasurementSource(BaseMeasurementSource):
    """Streams validated recorded channels as MeasurementMessage records."""

    def __init__(self, recording_path: str | Path, *, source_id: str = "TX_REPLAY_01", max_records: int | None = None) -> None:
        self.recording_path = Path(recording_path)
        self.source_id = source_id
        self.max_records = max_records
        self._stream: PairedRecordingStreamSource | None = None

    def connect(self) -> None:
        self._stream = PairedRecordingStreamSource(
            self.recording_path, transformer_id=self.source_id, max_records=self.max_records
        )

    def read_messages(self) -> Iterator[MeasurementMessage]:
        if self._stream is None:
            raise RuntimeError("Call connect() before reading messages")
        seq = 0
        for evt in self._stream:
            q_flag = "conflicting_duplicate" if evt.quality_flags.get("conflicting_duplicate_timestamp_flag") else "ok"
            ts_iso = evt.source_timestamp.isoformat()
            for ch, val in evt.measurements.items():
                yield MeasurementMessage(
                    source_id=self.source_id,
                    timestamp=ts_iso,
                    channel_name=ch,
                    value=float(val),
                    unit="unknown",
                    data_quality_flag=q_flag,
                    sequence_number=seq,
                )
                seq += 1

    def close(self) -> None:
        self._stream = None
