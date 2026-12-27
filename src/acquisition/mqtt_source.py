"""Phase 7 placeholder for MQTT telemetry gateway ingestion (inactive in Phase 6)."""
from __future__ import annotations

from typing import Iterator

from src.acquisition.base_source import BaseMeasurementSource, MeasurementMessage


class MQTTMeasurementSource(BaseMeasurementSource):
    """Safe placeholder for future local-network MQTT ingestion on Raspberry Pi 5."""

    def __init__(self, broker_host: str, topic: str, port: int = 1883) -> None:
        self.broker_host = broker_host
        self.topic = topic
        self.port = port

    def connect(self) -> None:
        raise NotImplementedError("Live MQTT broker acquisition is deferred to Phase 7.")

    def read_messages(self) -> Iterator[MeasurementMessage]:
        raise NotImplementedError("Live MQTT broker acquisition is deferred to Phase 7.")

    def close(self) -> None:
        return None
