# Phase 7 ESP32-to-Raspberry Pi Communication Protocol

**Primary Transport:** USB Serial (`115200 baud`, `8N1`, newline-delimited frames) via `src/acquisition/serial_receiver.py`.  
**Optional Transport:** Local authenticated MQTT (`src/acquisition/mqtt_receiver.py`, credentials read from environment variables `IRON_MQTT_USER`/`IRON_MQTT_PASS`).

## Frame Format & Integrity
```
<compact_json>|CRC:<4_HEX_CRC16_CCITT>\n
```
- **Checksum:** CRC-16/CCITT (`poly = 0x1021`, `init = 0xFFFF`), implemented identically in `firmware/esp32/src/communication.cpp` and `src/acquisition/message_decoder.py`.
- **Sequence & Timestamp Separation:** ESP32 assigns monotonic `sequence_number` and `mono_ms:<uptime>` `source_timestamp` (plus `transmission_timestamp`). The Raspberry Pi gateway records `reception_timestamp_utc` separately and tracks packet gaps, duplicates, and out-of-order frames via `PacketSequenceTracker`.
- **Malformed Packet Policy:** Any CRC mismatch, missing required field, or non-finite numeric reading raises `PacketDecodeError` and increments `decode_errors` without entering downstream inference.
