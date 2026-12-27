"""Phase 7 hardware-independent acquisition abstraction and common message schema."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator


@dataclass(frozen=True)
class MeasurementMessage:
    """Standard single-channel measurement message for future distributed acquisition."""

    source_id: str
    timestamp: str
    channel_name: str
    value: float
    unit: str
    data_quality_flag: str
    sequence_number: int


class BaseMeasurementSource(ABC):
    """Abstract measurement source separating acquisition from Raspberry Pi inference."""

    @abstractmethod
    def connect(self) -> None:
        """Open source connection (or recording handle)."""

    @abstractmethod
    def read_messages(self) -> Iterator[MeasurementMessage]:
        """Yield MeasurementMessage objects sequentially."""

    @abstractmethod
    def close(self) -> None:
        """Release source resources cleanly."""
