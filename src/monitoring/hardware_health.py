"""ESP32 and Raspberry Pi gateway health monitoring (connectivity != calibration)."""
from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import shutil
from typing import Any

from src.acquisition.stream_interface import MeasurementEvent
from src.runtime.performance_monitor import _process_rss_mb


def _read_linux_soc_temp_c() -> float | None:
    thermal_file = Path("/sys/class/thermal/thermal_zone0/temp")
    if not thermal_file.is_file():
        return None
    try:
        return float(int(thermal_file.read_text(encoding="utf-8").strip()) / 1000.0)
    except Exception:
        return None


class DeviceHealthMonitor:
    """Tracks ESP32 acquisition health and Raspberry Pi / gateway host resources."""

    def __init__(self, *, stale_timeout_seconds: float = 5.0) -> None:
        self.stale_timeout_seconds = float(stale_timeout_seconds)
        self.esp32_connected: bool = False
        self.device_id: str | None = None
        self.firmware_version: str | None = None
        self.last_sequence: int | None = None
        self.last_packet_utc: datetime | None = None
        self.uptime_ms: int | None = None
        self.free_heap_bytes: int | None = None
        self.sensor_errors: int = 0
        self.tx_errors: int = 0
        self.packet_loss_rate: float = 0.0
        self.duplicate_packets: int = 0
        self.out_of_order_packets: int = 0
        self.db_healthy: bool = True
        self.service_healthy: bool = True

    def update_from_event(self, event: MeasurementEvent) -> dict[str, Any]:
        q = event.quality_flags
        seq_st = q.get("sequence_status") or {}
        dev_h = q.get("device_health") or {}
        self.esp32_connected = True
        self.device_id = event.transformer_id
        if "@" in event.source_name:
            self.firmware_version = event.source_name.split("@", 1)[1]
        self.last_sequence = event.metadata.get("sequence_number")
        self.last_packet_utc = datetime.now(timezone.utc)
        self.uptime_ms = dev_h.get("uptime_ms")
        self.free_heap_bytes = dev_h.get("free_heap_bytes")
        self.sensor_errors = int(dev_h.get("sensor_errors", self.sensor_errors))
        self.tx_errors = int(dev_h.get("tx_errors", self.tx_errors))
        self.packet_loss_rate = float(seq_st.get("packet_loss_rate", 0.0))
        if seq_st.get("is_duplicate"):
            self.duplicate_packets += 1
        if seq_st.get("is_out_of_order"):
            self.out_of_order_packets += 1
        return self.snapshot()

    def mark_disconnected(self) -> dict[str, Any]:
        self.esp32_connected = False
        return self.snapshot()

    def is_stale(self) -> bool:
        if self.last_packet_utc is None:
            return False
        age = (datetime.now(timezone.utc) - self.last_packet_utc).total_seconds()
        return age > self.stale_timeout_seconds

    def snapshot(self, *, storage_path: str | Path = ".") -> dict[str, Any]:
        disk = shutil.disk_usage(Path(storage_path))
        return {
            "esp32": {
                "connected": self.esp32_connected,
                "device_id": self.device_id,
                "firmware_version": self.firmware_version,
                "last_sequence": self.last_sequence,
                "last_packet_utc": self.last_packet_utc.isoformat() if self.last_packet_utc else None,
                "uptime_ms": self.uptime_ms,
                "free_heap_bytes": self.free_heap_bytes,
                "sensor_errors": self.sensor_errors,
                "tx_errors": self.tx_errors,
                "packet_loss_rate": self.packet_loss_rate,
                "duplicate_packets": self.duplicate_packets,
                "out_of_order_packets": self.out_of_order_packets,
                "stale_data": self.is_stale(),
            },
            "gateway": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "logical_cpus": os.cpu_count(),
                "rss_memory_mb": _process_rss_mb(),
                "disk_free_gb": float(disk.free / (1024.0 ** 3)),
                "soc_temperature_c": _read_linux_soc_temp_c(),
                "database_healthy": self.db_healthy,
                "inference_service_healthy": self.service_healthy,
            },
            "note": "Hardware connectivity does not guarantee sensor calibration or measurement accuracy.",
        }
