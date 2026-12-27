# Phase 7 Sensor Calibration & Validation Framework

**Configuration:** `configs/hardware_sensors.yaml`  
**Implementation:** `src/acquisition/calibration.py`, `firmware/esp32/src/calibration.*`

## Current Calibration Status
Because no physical sensors are connected on this workstation, **all channels (`voltage_v`, `current_a`, `surface_temp_c`, `ambient_temp_c`) remain explicitly marked `calibration_status = "uncalibrated"`** (`offset = 0.0`, `gain = 1.0`). No calibration constants were invented.

## Validation Capabilities Implemented
- **Offset/Gain Application:** Applied only when `calibrated: true`; uncalibrated readings retain raw units and carry `calibration_status: "uncalibrated"` into SQLite and alerts (`SENSOR_UNCALIBRATED`).
- **Range & Disconnect Detection:** Readings outside `[valid_min, valid_max]` flag `out_of_range`; sentinel/NaN values flag `disconnected` (`SENSOR_DISCONNECTED`).
- **Bench Reference Comparison (`evaluate_reference_comparison`):** Computes `mean_bias`, `max_abs_error`, `mae`, `rmse`, and `mean_relative_error` against reference instruments (explicitly labeled bench accuracy indicators, not formal traceable metrology calibration).
