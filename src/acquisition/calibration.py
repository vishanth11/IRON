"""Sensor calibration, range validation, and reference-instrument accuracy assessment."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml


@dataclass(frozen=True)
class SensorCalibrationSpec:
    channel: str
    sensor_id: str
    sensor_model: str
    unit: str
    valid_min: float
    valid_max: float
    offset: float
    gain: float
    calibrated: bool
    calibration_date: str | None
    calibration_source: str | None
    reference_instrument: str | None

    @property
    def status(self) -> str:
        return "calibrated" if self.calibrated else "uncalibrated"


class CalibrationValidator:
    """Applies verified calibration transforms and enforces range/plausibility bounds."""

    def __init__(self, config_path: str | Path = "configs/hardware_sensors.yaml") -> None:
        cfg_file = Path(config_path)
        if not cfg_file.is_file():
            raise FileNotFoundError(f"Hardware sensor config missing: {cfg_file}")
        raw = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
        self.config = raw
        self.specs: dict[str, SensorCalibrationSpec] = {}
        for ch, info in (raw.get("sensors") or {}).items():
            self.specs[ch] = SensorCalibrationSpec(
                channel=ch,
                sensor_id=str(info.get("sensor_id", ch)),
                sensor_model=str(info.get("sensor_model", "unknown")),
                unit=str(info.get("unit", "unknown")),
                valid_min=float(info.get("valid_min", -1e9)),
                valid_max=float(info.get("valid_max", 1e9)),
                offset=float(info.get("calibration_offset", 0.0)),
                gain=float(info.get("calibration_gain", 1.0)),
                calibrated=bool(info.get("calibrated", False)),
                calibration_date=info.get("calibration_date"),
                calibration_source=info.get("calibration_source"),
                reference_instrument=info.get("reference_instrument"),
            )

    def apply_and_validate(
        self,
        channel: str,
        raw_value: float | None,
        *,
        reported_quality: str = "valid",
    ) -> dict[str, Any]:
        spec = self.specs.get(channel)
        if spec is None:
            return {
                "channel": channel,
                "value": raw_value,
                "unit": "unknown",
                "calibration_status": "uncalibrated",
                "quality": "unknown_channel" if raw_value is not None else "disconnected",
            }
        if reported_quality in {"disconnected", "uninitialized"} or raw_value is None or not np.isfinite(raw_value):
            return {
                "channel": channel,
                "sensor_id": spec.sensor_id,
                "value": float("nan"),
                "unit": spec.unit,
                "calibration_status": spec.status,
                "quality": "disconnected" if reported_quality == "disconnected" else "invalid",
            }

        corrected = (float(raw_value) * spec.gain + spec.offset) if spec.calibrated else float(raw_value)
        in_range = spec.valid_min <= corrected <= spec.valid_max
        quality = "valid" if (reported_quality == "valid" and in_range) else "out_of_range"
        return {
            "channel": channel,
            "sensor_id": spec.sensor_id,
            "value": corrected,
            "unit": spec.unit,
            "calibration_status": spec.status,
            "quality": quality,
        }


def evaluate_reference_comparison(
    measured: np.ndarray,
    reference: np.ndarray,
) -> dict[str, float]:
    """Compute bench accuracy indicators against reference equipment (not formal metrology)."""
    m = np.asarray(measured, dtype=float)
    r = np.asarray(reference, dtype=float)
    if len(m) != len(r) or not len(m) or not (np.isfinite(m).all() and np.isfinite(r).all()):
        raise ValueError("Aligned finite arrays required for calibration comparison")
    err = m - r
    abs_err = np.abs(err)
    denom = np.where(np.abs(r) > 1e-9, np.abs(r), np.nan)
    rel_err = abs_err / denom
    return {
        "n_points": int(len(m)),
        "mean_bias": float(np.mean(err)),
        "max_abs_error": float(np.max(abs_err)),
        "mae": float(np.mean(abs_err)),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mean_relative_error": float(np.nanmean(rel_err)) if np.isfinite(rel_err).any() else float("nan"),
    }
