"""Unified ESP32 hardware client + simulated test-signal adapter producing MeasurementEvent."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any, Iterator

import numpy as np
import pandas as pd

from src.acquisition.calibration import CalibrationValidator
from src.acquisition.message_decoder import DecodedPacket, PacketSequenceTracker, compute_crc16_ccitt, decode_esp32_frame
from src.acquisition.stream_interface import MeasurementEvent, StreamSource


class ESP32HardwareSource(StreamSource):
    """Converts validated ESP32 packets into the common Phase 5 MeasurementEvent schema."""

    def __init__(
        self,
        *,
        calibration_config: str = "configs/hardware_sensors.yaml",
        require_crc: bool = True,
    ) -> None:
        self.calibrator = CalibrationValidator(calibration_config)
        self.seq_tracker = PacketSequenceTracker()
        self.require_crc = require_crc
        self.events_emitted: int = 0
        self.last_packet: DecodedPacket | None = None
        self.last_seq_status: dict[str, Any] = {}

    def total_events(self) -> int:
        return self.events_emitted

    def packet_to_event(self, pkt: DecodedPacket) -> MeasurementEvent:
        """Transform a decoded ESP32 packet into the common downstream MeasurementEvent."""
        seq_status = self.seq_tracker.check(pkt.sequence_number)
        self.last_packet = pkt
        self.last_seq_status = seq_status

        measurements: dict[str, float] = {}
        units: dict[str, str] = {}
        cal_statuses: dict[str, str] = {}
        qualities: dict[str, str] = {}

        for ch, info in pkt.measurements.items():
            res = self.calibrator.apply_and_validate(
                ch, info.get("value"), reported_quality=str(info.get("quality", "valid"))
            )
            measurements[ch] = float(res["value"]) if res["value"] is not None else float("nan")
            units[ch] = str(res["unit"])
            cal_statuses[ch] = str(res["calibration_status"])
            qualities[ch] = str(res["quality"])

        # Preserve ESP32 monotonic source time separately in metadata; assign monotonic or UTC reception time
        if pkt.source_timestamp_raw.startswith("mono_ms:"):
            src_ts = pd.Timestamp(pkt.reception_timestamp_utc)
            ts_origin = "monotonic_uptime_mapped_at_gateway"
        else:
            src_ts = pd.Timestamp(pkt.source_timestamp_raw)
            ts_origin = "device_clock"

        idx = self.events_emitted
        self.events_emitted += 1
        return MeasurementEvent(
            event_index=idx,
            source_timestamp=src_ts,
            processing_timestamp=datetime.now(timezone.utc),
            modality="hardware_bench",
            source_name=f"{pkt.device_id}@{pkt.firmware_version}",
            transformer_id=pkt.device_id,
            measurements=measurements,
            quality_flags={
                "channel_qualities": qualities,
                "calibration_statuses": cal_statuses,
                "units": units,
                "crc_verified": pkt.crc_verified,
                "sequence_status": seq_status,
                "data_source": pkt.data_source,
                "timestamp_origin": ts_origin,
                "source_timestamp_raw": pkt.source_timestamp_raw,
                "transmission_timestamp_raw": pkt.transmission_timestamp_raw,
                "reception_timestamp_utc": pkt.reception_timestamp_utc,
                "device_health": pkt.health,
            },
            metadata={
                "sample_id": f"{pkt.device_id}_seq{pkt.sequence_number}",
                "sequence_number": pkt.sequence_number,
                "acquisition_mode": "real_hardware" if pkt.data_source == "real_hardware" else "synthetic_test",
            },
        )

    def decode_and_convert(self, raw_frame: str) -> MeasurementEvent:
        pkt = decode_esp32_frame(raw_frame, require_crc=self.require_crc)
        return self.packet_to_event(pkt)

    def __iter__(self) -> Iterator[MeasurementEvent]:
        return iter(())


class SimulatedHardwareTestSource(ESP32HardwareSource):
    """Generates clearly labeled `synthetic_test` ESP32 frames when physical hardware is absent."""

    def generate_test_frame(
        self,
        *,
        sequence_number: int,
        voltage_v: float = 12.0,
        current_a: float = 0.5,
        surface_temp_c: float = 31.5,
        ambient_temp_c: float = 25.0,
        disconnected_channel: str | None = None,
    ) -> str:
        meas = {
            "voltage_v": {"value": None if disconnected_channel == "voltage_v" else voltage_v, "unit": "V", "quality": "disconnected" if disconnected_channel == "voltage_v" else "valid", "calibrated": False},
            "current_a": {"value": None if disconnected_channel == "current_a" else current_a, "unit": "A", "quality": "disconnected" if disconnected_channel == "current_a" else "valid", "calibrated": False},
            "surface_temp_c": {"value": None if disconnected_channel == "surface_temp_c" else surface_temp_c, "unit": "degC", "quality": "disconnected" if disconnected_channel == "surface_temp_c" else "valid", "calibrated": False},
            "ambient_temp_c": {"value": None if disconnected_channel == "ambient_temp_c" else ambient_temp_c, "unit": "degC", "quality": "disconnected" if disconnected_channel == "ambient_temp_c" else "valid", "calibrated": False},
        }
        payload = {
            "device_id": "esp32_sim_01",
            "firmware_version": "1.0.0-sim",
            "sequence_number": int(sequence_number),
            "source_timestamp": f"mono_ms:{sequence_number * 1000}",
            "transmission_timestamp": f"mono_ms:{sequence_number * 1000 + 5}",
            "data_source": "synthetic_test",
            "measurements": meas,
            "health": {"uptime_ms": sequence_number * 1000, "free_heap_bytes": 210000, "sensor_errors": 1 if disconnected_channel else 0, "tx_errors": 0},
        }
        raw_json = json.dumps(payload, separators=(",", ":"))
        crc = compute_crc16_ccitt(raw_json.encode("utf-8"))
        return f"{raw_json}|CRC:{crc:04X}"
