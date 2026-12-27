# Phase 7 Sensor Configuration & Sampling Specification

**Primary Transport:** USB Serial (`115200 baud`, newline-delimited JSON frames with CRC-16/CCITT or FNV/CRC32 integrity field), with extensible Wi-Fi MQTT receiver (`src/acquisition/mqtt_receiver.py`).  
**Electrical Safety:** Low-voltage isolated bench or isolated laboratory signal source only (`<= 24 V AC/DC`, fused, enclosed, qualified supervision).

## Sensor Channel Schema (Configurable via `configs/hardware_sensors.yaml`)

| Channel ID | Measurement | Unit | Expected Valid Range (Demo Bench) | Sampling Rate | Interface | Calibration Status |
|---|---|---|---|---|---|---|
| `voltage_v` | Isolated low-voltage channel | `V` | `0.0 – 30.0 V` | `1.0 Hz` (`1000 ms` poll) | External I2C ADC / scaled isolated transducer | `uncalibrated` until bench reference fit |
| `current_a` | Isolated current channel | `A` | `0.0 – 10.0 A` | `1.0 Hz` (`1000 ms` poll) | Isolated Hall-effect / CT + clamp | `uncalibrated` until bench reference fit |
| `surface_temp_c` | Demonstration surface temperature | `degC` | `-10.0 – 120.0 degC` | `0.5 Hz` (`2000 ms` poll) | Digital 1-Wire / insulated NTC | `uncalibrated` until reference probe check |
| `ambient_temp_c` | Ambient room temperature | `degC` | `-10.0 – 60.0 degC` | `0.5 Hz` (`2000 ms` poll) | Digital 1-Wire / I2C | `uncalibrated` until reference probe check |

*Note:* Sampling at `0.5–1.0 Hz` avoids unvalidated high-rate waveform claims and aligns with ESP32 non-blocking polling, serial throughput, and Raspberry Pi 5 bounded buffering.
