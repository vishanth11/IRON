"""Source vs processing timestamp integrity and playback pacing tracker."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import pandas as pd


@dataclass(frozen=True)
class TimestampAssessment:
    """Timing diagnostics for one sequential observation."""

    source_timestamp: pd.Timestamp
    processing_timestamp: datetime
    interval_seconds: float | None
    is_duplicate: bool
    is_out_of_order: bool
    is_irregular_interval: bool
    is_missing_gap: bool
    suggested_sleep_seconds: float


class RuntimeTimestampManager:
    """Preserves original recording timestamps while pacing accelerated replay."""

    def __init__(
        self,
        *,
        nominal_interval_seconds: float = 900.0,
        missing_gap_threshold_seconds: float = 3600.0,
        max_sleep_seconds: float = 2.0,
    ) -> None:
        self.nominal_interval_seconds = float(nominal_interval_seconds)
        self.missing_gap_threshold_seconds = float(missing_gap_threshold_seconds)
        self.max_sleep_seconds = float(max_sleep_seconds)
        self.last_source_timestamp: pd.Timestamp | None = None
        self.duplicate_timestamps: int = 0
        self.out_of_order_timestamps: int = 0
        self.missing_gaps: int = 0

    def reset(self) -> None:
        self.last_source_timestamp = None
        self.duplicate_timestamps = 0
        self.out_of_order_timestamps = 0
        self.missing_gaps = 0

    def process(
        self,
        source_timestamp: pd.Timestamp,
        *,
        playback_speed: float = 1.0,
        fast_mode: bool = True,
    ) -> TimestampAssessment:
        """Assess source-time cadence without altering the original source timestamp."""
        src = pd.Timestamp(source_timestamp)
        proc = datetime.now(timezone.utc)
        interval: float | None = None
        is_dup = False
        is_ooo = False
        is_irreg = False
        is_gap = False
        sleep_sec = 0.0

        if self.last_source_timestamp is not None:
            interval = float((src - self.last_source_timestamp).total_seconds())
            if interval == 0.0:
                is_dup = True
                self.duplicate_timestamps += 1
            elif interval < 0.0:
                is_ooo = True
                self.out_of_order_timestamps += 1
            else:
                if abs(interval - self.nominal_interval_seconds) > 60.0:
                    is_irreg = True
                if interval > self.missing_gap_threshold_seconds:
                    is_gap = True
                    self.missing_gaps += 1
                if not fast_mode and playback_speed > 0.0:
                    sleep_sec = min(self.max_sleep_seconds, interval / float(playback_speed))

        if not is_ooo:
            self.last_source_timestamp = src

        return TimestampAssessment(
            source_timestamp=src,
            processing_timestamp=proc,
            interval_seconds=interval,
            is_duplicate=is_dup,
            is_out_of_order=is_ooo,
            is_irregular_interval=is_irreg,
            is_missing_gap=is_gap,
            suggested_sleep_seconds=sleep_sec,
        )
