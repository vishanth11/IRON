# Demonstration Procedure — Mode 2: Physical Hardware Monitoring (Pending Hardware)

> **Pre-condition:** Execute ONLY when physical Raspberry Pi 5, ESP32, and galvanically isolated, fused low-voltage sensors (`<= 30 V`) are connected and verified under qualified supervision.

1. Verify bench safety checklist (`deployment/raspberry_pi/hardware_setup.md`).
2. Compile and flash `firmware/esp32/` via PlatformIO (`pio run --target upload`).
3. On Raspberry Pi 5, run `bash deployment/raspberry_pi/install_hardware_dependencies.sh` and `diagnostics/check_hardware.py`.
4. Calibrate sensors against reference instruments and update `configs/hardware_sensors.yaml` (`calibrated: true` only after verification).
5. Start local edge service (`bash deployment/raspberry_pi/start_edge_service.sh`) and verify `/health`.
6. Open **Page 10 (Hardware Center)** in `MODE B`, confirm `ESP32 Connected = True`, inspect `real_hardware` rows, calibration status, packet loss, and verify `INCOMPATIBLE_INPUT_DOMAIN` blocks Kaggle weights until a hardware-domain model is trained.
