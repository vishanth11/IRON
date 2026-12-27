"""USB Serial packet receiver for ESP32 acquisition with bounded queue and reconnect."""
from __future__ import annotations

import importlib.util
import logging
import queue
import threading
import time
from typing import Any

from src.acquisition.message_decoder import DecodedPacket, PacketDecodeError, decode_esp32_frame

logger = logging.getLogger(__name__)


class SerialPacketReceiver:
    """Reads CRC-verified ESP32 frames over USB Serial without blocking inference."""

    def __init__(
        self,
        port: str,
        *,
        baudrate: int = 115200,
        timeout_seconds: float = 2.0,
        max_queue_size: int = 256,
        require_crc: bool = True,
    ) -> None:
        self.port = port
        self.baudrate = int(baudrate)
        self.timeout_seconds = float(timeout_seconds)
        self.require_crc = bool(require_crc)
        self.queue: queue.Queue[DecodedPacket] = queue.Queue(maxsize=max_queue_size)
        self._serial: Any = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.decode_errors: int = 0
        self.connection_errors: int = 0
        self.connected: bool = False

    def connect(self) -> None:
        if importlib.util.find_spec("serial") is None:
            raise ImportError("pyserial is not installed; install pyserial on the Raspberry Pi gateway")
        import serial  # type: ignore

        self._serial = serial.Serial(self.port, baudrate=self.baudrate, timeout=self.timeout_seconds)
        self.connected = True

    def start_reader(self) -> None:
        if not self.connected:
            self.connect()
        self._stop.clear()
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def ingest_raw_line(self, line: str) -> DecodedPacket | None:
        """Decode one frame and enqueue it safely (used by serial loop and software tests)."""
        try:
            pkt = decode_esp32_frame(line, require_crc=self.require_crc)
        except PacketDecodeError as exc:
            self.decode_errors += 1
            logger.warning("Rejected malformed serial frame: %s", exc)
            return None
        if self.queue.full():
            try:
                self.queue.get_nowait()  # drop oldest to keep bounded real-time buffer
            except queue.Empty:
                pass
        self.queue.put_nowait(pkt)
        return pkt

    def _read_loop(self) -> None:
        while not self._stop.is_set():
            try:
                raw = self._serial.readline()
                if not raw:
                    continue
                line = raw.decode("utf-8", errors="replace")
                self.ingest_raw_line(line)
            except Exception as exc:
                self.connected = False
                self.connection_errors += 1
                logger.error("Serial read error on %s: %s", self.port, exc)
                time.sleep(1.0)
                try:
                    self.connect()
                except Exception:
                    pass

    def get_packet(self, timeout: float = 0.5) -> DecodedPacket | None:
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        if self._serial is not None:
            try:
                self._serial.close()
            except Exception:
                pass
        self.connected = False
