"""Diagnostics helper inspecting serial ports, hardware config, and safety flags."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import yaml


def run_diagnostics(root: str | Path = ".") -> dict:
    r = Path(root)
    cfg = yaml.safe_load((r / "configs" / "hardware_sensors.yaml").read_text(encoding="utf-8")) or {}
    has_serial = importlib.util.find_spec("serial") is not None
    ports = []
    if has_serial:
        import serial.tools.list_ports  # type: ignore

        ports = [p.device for p in serial.tools.list_ports.comports()]
    return {
        "allow_physical_acquisition": bool(cfg.get("safety", {}).get("allow_physical_acquisition", False)),
        "pyserial_installed": has_serial,
        "detected_serial_ports": ports,
        "sensors_configured": list((cfg.get("sensors") or {}).keys()),
    }


if __name__ == "__main__":
    print(json.dumps(run_diagnostics("."), indent=2))
