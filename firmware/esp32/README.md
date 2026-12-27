# ESP32 Sensor Acquisition Firmware (`firmware/esp32`)

> **Build Status:** Source project prepared for PlatformIO (`espressif32` / Arduino framework). Not compiled on this workstation because PlatformIO / ESP-IDF is not installed locally.
> **Electrical Safety:** Designed exclusively for isolated low-voltage bench sensors (`<= 3.3 V` ADC pin limit, galvanic isolation, current limiting, and fusing). Never wire directly to mains voltage.

## Architecture
- `include/config.h` — Pin assignments, non-blocking polling intervals (`1000 ms` electrical, `2000 ms` thermal), valid plausibility bounds, serial baud (`115200`), and watchdog timeout.
- `src/sensor_manager.*` — Modular channel adapters (voltage, current, surface temperature, ambient temperature) with range & disconnect checks.
- `src/calibration.*` — Offset/gain calibration metadata (`uncalibrated` by default until reference fit).
- `src/timestamp_manager.*` — Monotonic sequence numbers and `millis()` source timestamps.
- `src/data_acquisition.*` — Non-blocking ring-buffered sample scheduling.
- `src/communication.*` — Newline-delimited JSON framing with CRC-16/CCITT checksum over USB Serial.
- `src/health_monitor.*` — Free heap, uptime, acquisition errors, and watchdog resets.

## Build & Flash (When PlatformIO and Physical Hardware Are Available)
```bash
cd firmware/esp32
pio run
pio run --target upload
pio device monitor --baud 115200
```
