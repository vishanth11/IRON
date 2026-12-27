"""Phase 7 placeholder for ESP32 / STM32 isolated serial acquisition (inactive in Phase 6)."""
from __future__ import annotations

from typing import Iterator

from src.acquisition.base_source import BaseMeasurementSource, MeasurementMessage


class SerialMeasurementSource(BaseMeasurementSource):
    """Safe placeholder for future UART/USB acquisition from ESP32 or STM32 nodes."""

    def __init__(self, port: str, baudrate: int = 115200, device_family: str = "ESP32") -> None:
        self.port = port
        self.baudrate = baudrate
        self.device_family = device_family

    def connect(self) -> None:
        raise NotImplementedError("Physical serial acquisition is deferred to Phase 7 (safety boundary active).")

    def read_messages(self) -> Iterator[MeasurementMessage]:
        raise NotImplementedError("Physical serial acquisition is deferred to Phase 7.")

    def close(self) -> None:
        return None
