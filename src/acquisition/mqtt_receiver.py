"""Optional authenticated MQTT telemetry receiver for ESP32-to-Raspberry Pi transport."""
from __future__ import annotations

import importlib.util
import logging
import os
import queue
from typing import Any

from src.acquisition.message_decoder import DecodedPacket, PacketDecodeError, decode_esp32_frame

logger = logging.getLogger(__name__)


class MQTTPacketReceiver:
    """Bounded-queue MQTT receiver requiring explicit host/auth configuration (no hardcoded secrets)."""

    def __init__(
        self,
        broker_host: str,
        topic: str,
        *,
        port: int = 1883,
        username_env: str = "IRON_MQTT_USER",
        password_env: str = "IRON_MQTT_PASS",
        max_queue_size: int = 256,
        require_crc: bool = False,
    ) -> None:
        self.broker_host = broker_host
        self.topic = topic
        self.port = int(port)
        self.username_env = username_env
        self.password_env = password_env
        self.require_crc = bool(require_crc)
        self.queue: queue.Queue[DecodedPacket] = queue.Queue(maxsize=max_queue_size)
        self._client: Any = None
        self.connected: bool = False
        self.decode_errors: int = 0

    def connect(self) -> None:
        if importlib.util.find_spec("paho") is None:
            raise ImportError("paho-mqtt is not installed; install paho-mqtt only if MQTT transport is enabled")
        import paho.mqtt.client as mqtt  # type: ignore

        client = mqtt.Client()
        user = os.environ.get(self.username_env)
        pw = os.environ.get(self.password_env)
        if user and pw:
            client.username_pw_set(user, pw)

        def _on_message(_client, _userdata, msg):
            self.ingest_payload(msg.payload.decode("utf-8", errors="replace"))

        client.on_message = _on_message
        client.connect(self.broker_host, self.port, keepalive=30)
        client.subscribe(self.topic, qos=1)
        client.loop_start()
        self._client = client
        self.connected = True

    def ingest_payload(self, payload_text: str) -> DecodedPacket | None:
        try:
            pkt = decode_esp32_frame(payload_text, require_crc=self.require_crc)
        except PacketDecodeError as exc:
            self.decode_errors += 1
            logger.warning("Rejected malformed MQTT frame: %s", exc)
            return None
        if self.queue.full():
            try:
                self.queue.get_nowait()
            except queue.Empty:
                pass
        self.queue.put_nowait(pkt)
        return pkt

    def get_packet(self, timeout: float = 0.5) -> DecodedPacket | None:
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self) -> None:
        if self._client is not None:
            self._client.loop_stop()
            self._client.disconnect()
        self.connected = False
