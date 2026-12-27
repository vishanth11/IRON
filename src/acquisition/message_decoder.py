"""Validated ESP32 packet framing, CRC-16/CCITT verification, and sequence tracking."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from typing import Any

import numpy as np


def compute_crc16_ccitt(data: bytes) -> int:
    """Compute CRC-16/CCITT (poly 0x1021, init 0xFFFF) matching ESP32 firmware."""
    crc = 0xFFFF
    for b in data:
        crc ^= (b << 8)
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else (crc << 1) & 0xFFFF
    return crc


class PacketDecodeError(ValueError):
    """Raised when an incoming ESP32 packet fails framing, CRC, or schema validation."""


@dataclass(frozen=True)
class DecodedPacket:
    device_id: str
    firmware_version: str
    sequence_number: int
    source_timestamp_raw: str
    transmission_timestamp_raw: str
    reception_timestamp_utc: str
    data_source: str
    measurements: dict[str, dict[str, Any]]
    health: dict[str, Any]
    crc_verified: bool


def decode_esp32_frame(raw_line: str, *, require_crc: bool = True) -> DecodedPacket:
    """Decode `<json>|CRC:<hex>` (or plain JSON if require_crc=False) and validate fields."""
    line = raw_line.strip()
    if not line:
        raise PacketDecodeError("Empty frame")

    crc_verified = False
    if "|CRC:" in line:
        json_part, crc_part = line.rsplit("|CRC:", 1)
        expected = compute_crc16_ccitt(json_part.encode("utf-8"))
        try:
            got = int(crc_part.strip(), 16)
        except ValueError as exc:
            raise PacketDecodeError(f"Malformed CRC hex: {crc_part}") from exc
        if expected != got:
            raise PacketDecodeError(f"CRC mismatch: expected {expected:04X}, got {got:04X}")
        crc_verified = True
        payload_str = json_part
    else:
        if require_crc:
            raise PacketDecodeError("Missing mandatory |CRC: trailer")
        payload_str = line

    try:
        obj = json.loads(payload_str)
    except json.JSONDecodeError as exc:
        raise PacketDecodeError(f"Invalid JSON payload: {exc}") from exc

    if not isinstance(obj, dict):
        raise PacketDecodeError("Packet JSON must be an object")
    for req in ("device_id", "sequence_number", "source_timestamp", "measurements"):
        if req not in obj:
            raise PacketDecodeError(f"Missing required packet key: {req}")

    try:
        seq = int(obj["sequence_number"])
    except (TypeError, ValueError) as exc:
        raise PacketDecodeError("sequence_number must be an integer") from exc
    if seq < 0:
        raise PacketDecodeError("sequence_number must be non-negative")

    meas = obj.get("measurements")
    if not isinstance(meas, dict) or not meas:
        raise PacketDecodeError("measurements must be a nonempty dictionary")

    clean_meas: dict[str, dict[str, Any]] = {}
    for ch, info in meas.items():
        if not isinstance(info, dict):
            raise PacketDecodeError(f"Measurement entry '{ch}' must be an object")
        val = info.get("value")
        if val is not None:
            try:
                fval = float(val)
                if not np.isfinite(fval):
                    raise PacketDecodeError(f"Non-finite measurement for {ch}")
                val = fval
            except (TypeError, ValueError) as exc:
                raise PacketDecodeError(f"Non-numeric measurement for {ch}: {val}") from exc
        clean_meas[str(ch)] = {
            "value": val,
            "unit": str(info.get("unit", "unknown")),
            "quality": str(info.get("quality", "valid")),
            "calibrated": bool(info.get("calibrated", False)),
        }

    return DecodedPacket(
        device_id=str(obj["device_id"]),
        firmware_version=str(obj.get("firmware_version", "unknown")),
        sequence_number=seq,
        source_timestamp_raw=str(obj["source_timestamp"]),
        transmission_timestamp_raw=str(obj.get("transmission_timestamp", obj["source_timestamp"])),
        reception_timestamp_utc=datetime.now(timezone.utc).isoformat(),
        data_source=str(obj.get("data_source", "real_hardware")),
        measurements=clean_meas,
        health=dict(obj.get("health", {})),
        crc_verified=crc_verified,
    )


class PacketSequenceTracker:
    """Detects packet loss gaps, duplicate sequences, and out-of-order frames."""

    def __init__(self) -> None:
        self.last_seq: int | None = None
        self.seen_seqs: set[int] = set()
        self.total_received: int = 0
        self.lost_packets: int = 0
        self.duplicate_packets: int = 0
        self.out_of_order_packets: int = 0

    def check(self, seq: int) -> dict[str, Any]:
        self.total_received += 1
        is_dup = seq in self.seen_seqs
        is_ooo = False
        gap = 0
        if is_dup:
            self.duplicate_packets += 1
        else:
            self.seen_seqs.add(seq)
            if len(self.seen_seqs) > 4096:
                # Keep bounded set of recent sequences
                self.seen_seqs = set(sorted(self.seen_seqs)[-2048:])
            if self.last_seq is not None:
                if seq < self.last_seq:
                    is_ooo = True
                    self.out_of_order_packets += 1
                elif seq > self.last_seq + 1:
                    gap = seq - self.last_seq - 1
                    self.lost_packets += gap
            if not is_ooo:
                self.last_seq = seq
        expected_total = self.total_received + self.lost_packets
        loss_rate = float(self.lost_packets / expected_total) if expected_total > 0 else 0.0
        return {
            "sequence_number": seq,
            "is_duplicate": is_dup,
            "is_out_of_order": is_ooo,
            "packet_gap": gap,
            "packet_loss_rate": loss_rate,
        }
