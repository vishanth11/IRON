# Raspberry Pi 5 Hardware Setup & Safety Checklist

> **Safety Gate:** Do NOT set `allow_physical_acquisition: true` in `configs/hardware_sensors.yaml` until every item below is verified under qualified electrical supervision.

1. Verify all electrical sensors are galvanically isolated, fused, and rated above test voltage/current.
2. Connect only **low-voltage isolated demonstration sources** (`<= 30 V` / `<= 10 A` per `configs/hardware_sensors.yaml`). Never wire ESP32 pins directly to mains wiring.
3. Connect ESP32 to Raspberry Pi 5 via shielded USB data cable (`ls /dev/ttyUSB*` or `/dev/ttyACM*`).
4. Install hardware serial dependencies: `bash deployment/raspberry_pi/install_hardware_dependencies.sh`.
5. Run diagnostics: `.venv-edge/bin/python deployment/raspberry_pi/diagnostics/check_hardware.py`.
6. Enable systemd service only after manual bench verification:
   ```bash
   sudo cp deployment/raspberry_pi/service_configuration/iron-edge.service /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable --now iron-edge.service
   ```
