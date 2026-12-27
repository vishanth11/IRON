# Phase 7 Hardware & Software Readiness Audit

**Audit Date:** 2026-12-27  
**Host Inspected:** Windows 11 x86_64 development workstation (`Python 3.12.10`)  
**Overall Readiness:** **SOFTWARE & FIRMWARE INFRASTRUCTURE READY FOR HARDWARE-IN-THE-LOOP INTEGRATION; PHYSICAL HARDWARE TESTS PENDING DEVICE CONNECTION**

---

## 1. Software Readiness Verified (Phases 1–6)

| Component | Verified Path | State |
|---|---|---|
| Selected/Reference Model | `models/checkpoints/thermal_only__logistic_regression__seed42.joblib` | Present (`1,738 B`; no Phase 3 winner selected due to `3` validation positives) |
| Edge Export & Quantization | `models/exported/thermal_only__logistic_regression__seed42/` | `numpy_fp32` (`2,516 B`, `0.071 ms` dev median), `numpy_int8` (`1,697 B`), `torchscript_fp32/int8`; ONNX pending `onnx`/`onnxruntime`/`skl2onnx` on ARM64 target |
| Edge Runtime & Reliability | `src/deployment/edge_inference_engine.py`, `src/reliability/` | Vectorized Mahalanobis OOD (`0.397 ms`), entropy, abstention, SHA-256 verification |
| Phase 5 Replay & Alerts | `src/runtime/replay_controller.py`, `src/monitoring/alarm_manager.py` | Operational (`27` Phase 5 + `5` Phase 6 = `32` passing tests) |
| SQLite & API | `src/monitoring/database.py`, `src/deployment/edge_service.py` | Operational offline WAL database & local HTTP service |
| Dashboard | `app.py` | Pages 1–9 implemented (`streamlit` optional in env) |

---

## 2. Physical Hardware & Toolchain Inspection

| Item | Target Component | Inspected Host Status | Notes |
|---|---|---|---|
| Gateway SBC | Raspberry Pi 5 (ARM64) | **Not connected / not present locally** | Deployment bundle prepared in `deployment/raspberry_pi/` |
| Microcontroller | ESP32 development board | **Not connected** (only BT ports `COM5`/`COM6` status `Unknown`) | Firmware project prepared in `firmware/esp32/` |
| Embedded Toolchains | PlatformIO (`pio`), ESP-IDF (`idf.py`), `arduino-cli` | **Not installed** on host | Firmware build on physical target pending toolchain |
| Python Comm Libraries | `pyserial`, `paho-mqtt` | **Not installed** on host | Optional runtime adapters implemented with clean dependency guards |
| Sensors (Voltage, Current, Temp, ADC) | Isolated sensors & regulated PSU | **Not connected / unverified** | Specifications marked `unknown` pending actual hardware procurement |

---

## 3. Target Bill of Materials (BOM) & Compatibility Assessment

> [!WARNING]
> Because no physical sensors are connected on this workstation, exact manufacturer model numbers, output ranges, accuracy ratings, and isolation voltages below are **planning placeholders marked `unverified / unknown`** until physical components are inspected on the bench.

| Role | Recommended Isolated Component Class | Interface | Output / Rating Status | Isolation & Safety Gate |
|---|---|---|---|---|
| Edge Gateway | Raspberry Pi 5 (4 GB / 8 GB RAM, 64-bit OS) | USB-UART / Wi-Fi LAN | No native ADC | Powered by official USB-C PD PSU; offline local operation |
| Acquisition MCU | ESP32 DevKit (dual-core, 3.3 V logic) | USB Serial (`115200 bps`) / Wi-Fi | Internal 12-bit SAR ADC is nonlinear; external I2C ADC (e.g., ADS1115 16-bit) recommended if analog sensors used | Must remain isolated from mains; 3.3 V max pin input |
| Voltage Sensor | Isolated AC/DC voltage transducer (low-voltage bench step-down `<= 24 V AC/DC` ONLY) | Analog / I2C (via external ADC) | **Unknown until procured** | Galvanic isolation + fuse + current-limiting resistor required |
| Current Sensor | Isolated Hall-effect / CT sensor (e.g., ACS712 / SCT-013 with burden + clamp) | Analog (scaled `<= 3.3 V`) | **Unknown until procured** | Non-contact / isolated primary path; no exposed mains |
| Thermal Sensors | Digital isolated/insulated probes (e.g., DS18B20 1-Wire or NTC + thermistor divider) | 1-Wire digital / Analog | **Unknown until procured** | Insulated probe against surface; ambient probe separate |

**Mandatory Safety Gate:** Physical acquisition must NOT be enabled until every sensor's isolation rating, voltage divider/clamp limit, fusing, enclosure, and qualified electrical supervision are verified on a **low-voltage isolated demonstration setup**. On this workstation without hardware, Phase 7 uses deterministic test-signal generators explicitly tagged `synthetic_test`.
