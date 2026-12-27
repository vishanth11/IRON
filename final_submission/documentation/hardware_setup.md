# Hardware Setup & Safety Guide

> **Mandatory Safety Rule:** Never wire ESP32 pins to mains voltage. Use galvanically isolated, fused, current-limited low-voltage bench sensors (`<= 30 V`) under qualified supervision.

- **ESP32 Firmware:** Located in `firmware/esp32/` (PlatformIO/Arduino C++). Compile with `pio run` once PlatformIO is installed.
- **Raspberry Pi 5 Bundle:** Located in `deployment/raspberry_pi/` (`install.sh`, `install_hardware_dependencies.sh`, `run.sh`, `start_edge_service.sh`, `stop_edge_service.sh`, `health_check.sh`, `service_configuration/iron-edge.service`, `diagnostics/check_hardware.py`).
- **Physical Status:** Not executed on physical Raspberry Pi 5 or ESP32 hardware (`0` `real_hardware` rows). See `reports/phase7_hardware_readiness.md`.
