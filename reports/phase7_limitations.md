# Phase 7 Limitations & Remaining Physical Requirements

1. **No Physical Hardware Connected on Workstation:** Raspberry Pi 5, ESP32, isolated voltage/current transducers, and temperature probes were absent during implementation; physical measurements remain `0`.
2. **Firmware Not Compiled Locally:** PlatformIO (`pio`), ESP-IDF (`idf.py`), and `arduino-cli` are not installed on this Windows host; `firmware/esp32/` must be compiled with `pio run` once PlatformIO is installed.
3. **Python Serial/MQTT Libraries Not Installed Locally:** `pyserial` and `paho-mqtt` are absent on the workstation (`deployment/raspberry_pi/install_hardware_dependencies.sh` installs `pyserial` on the Pi).
4. **Sensors Uncalibrated:** All channels in `configs/hardware_sensors.yaml` default to `calibrated: false`; offset/gain calibration against reference instruments is required before quantitative measurements.
5. **Model-to-Hardware Domain Gap:** The Kaggle-trained `thermal_only` model (`WTI`, `ATI`, `OLI`) is incompatible with raw low-voltage bench sensors (`INCOMPATIBLE_INPUT_DOMAIN`); retraining on `real_hardware` data is required before claiming physical AI fault classification.
6. **Clock Synchronization:** Without an RTC or NTP/PTP lock on the ESP32, timestamps use monotonic uptime (`mono_ms:`) mapped to gateway reception time, introducing communication-jitter uncertainty.
