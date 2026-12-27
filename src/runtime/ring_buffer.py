"""Bounded chronological ring buffers for independent electrical and thermal streams."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class BufferedObservation:
    """Single timestamped observation stored inside a modality ring buffer."""

    source_timestamp: pd.Timestamp
    values: dict[str, float]
    quality_flags: dict[str, Any]
    sample_id: str


class MeasurementRingBuffer:
    """Chronological ring buffer tracking duplicates, gaps, and staleness per modality."""

    def __init__(
        self,
        modality: str,
        *,
        capacity: int = 256,
        expected_interval_seconds: float = 900.0,
        max_stale_seconds: float = 1800.0,
    ) -> None:
        if capacity < 1:
            raise ValueError("Ring buffer capacity must be positive")
        self.modality = modality
        self.capacity = capacity
        self.expected_interval_seconds = float(expected_interval_seconds)
        self.max_stale_seconds = float(max_stale_seconds)
        self._buffer: deque[BufferedObservation] = deque(maxlen=capacity)
        self.duplicate_count: int = 0
        self.out_of_order_count: int = 0
        self.missing_interval_count: int = 0
        self.total_accepted: int = 0

    def reset(self) -> None:
        self._buffer.clear()
        self.duplicate_count = 0
        self.out_of_order_count = 0
        self.missing_interval_count = 0
        self.total_accepted = 0

    def append(
        self,
        source_timestamp: pd.Timestamp,
        values: dict[str, float],
        *,
        quality_flags: dict[str, Any] | None = None,
        sample_id: str = "",
        allow_duplicate: bool = False,
    ) -> dict[str, Any]:
        """Append an observation while preserving chronological checks and flags."""
        ts = pd.Timestamp(source_timestamp)
        flags = dict(quality_flags or {})
        is_duplicate = False
        is_out_of_order = False
        is_gap = False
        gap_seconds: float | None = None

        if self._buffer:
            last_ts = self._buffer[-1].source_timestamp
            delta = (ts - last_ts).total_seconds()
            if delta == 0.0:
                is_duplicate = True
                self.duplicate_count += 1
                if not allow_duplicate:
                    return {
                        "accepted": False,
                        "reason": "duplicate_timestamp",
                        "is_duplicate": True,
                        "is_out_of_order": False,
                        "is_gap": False,
                        "gap_seconds": 0.0,
                    }
            elif delta < 0.0:
                is_out_of_order = True
                self.out_of_order_count += 1
                return {
                    "accepted": False,
                    "reason": "out_of_order_timestamp",
                    "is_duplicate": False,
                    "is_out_of_order": True,
                    "is_gap": False,
                    "gap_seconds": float(delta),
                }
            elif delta > self.expected_interval_seconds * 1.5:
                is_gap = True
                gap_seconds = float(delta)
                self.missing_interval_count += 1

        obs = BufferedObservation(
            source_timestamp=ts,
            values=dict(values),
            quality_flags=flags,
            sample_id=sample_id,
        )
        self._buffer.append(obs)
        self.total_accepted += 1
        return {
            "accepted": True,
            "reason": "ok",
            "is_duplicate": is_duplicate,
            "is_out_of_order": is_out_of_order,
            "is_gap": is_gap,
            "gap_seconds": gap_seconds,
        }

    def __len__(self) -> int:
        return len(self._buffer)

    def latest(self) -> BufferedObservation | None:
        return self._buffer[-1] if self._buffer else None

    def window(self, length: int) -> list[BufferedObservation]:
        if length <= 0:
            return []
        if len(self._buffer) < length:
            return list(self._buffer)
        return list(self._buffer)[-length:]

    def latest_at_or_before(
        self,
        reference_timestamp: pd.Timestamp,
        *,
        tolerance_seconds: float | None = None,
    ) -> tuple[BufferedObservation | None, float | None, bool]:
        """Find newest observation <= reference_timestamp and assess staleness."""
        if not self._buffer:
            return None, None, True
        ref = pd.Timestamp(reference_timestamp)
        tol = self.max_stale_seconds if tolerance_seconds is None else float(tolerance_seconds)
        for obs in reversed(self._buffer):
            if obs.source_timestamp <= ref:
                age = float((ref - obs.source_timestamp).total_seconds())
                return obs, age, age > tol
        return None, None, True

    def to_dataframe(self, columns: list[str] | None = None, length: int | None = None) -> pd.DataFrame:
        items = list(self._buffer) if length is None else self.window(length)
        if not items:
            return pd.DataFrame(columns=columns or [])
        rows = [item.values for item in items]
        df = pd.DataFrame(rows)
        if columns:
            for col in columns:
                if col not in df.columns:
                    df[col] = float("nan")
            df = df[columns]
        return df
