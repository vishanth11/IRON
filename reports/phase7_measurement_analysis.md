# Phase 7 Physical Measurement & Domain Analysis

**Physical Measurements Collected:** `0` (`real_hardware` count = `0`; no ESP32, Raspberry Pi 5, or sensors connected on workstation).

## Domain Compatibility Findings
As documented in `reports/phase7_model_hardware_compatibility.md`:
- The Kaggle-trained reference model (`thermal_only__logistic_regression__seed42`) requires `Overview:WTI` (binary `{0, 1}`), `Overview:ATI` (ambient indicator, unconfirmed units), and `Overview:OLI` (oil-level indicator, unconfirmed units).
- Because physical bench sensors (`voltage_v`, `current_a`, `surface_temp_c`, `ambient_temp_c`) do not match those units or indicators, `ModelHardwareCompatibilityGuard` classifies bench packets as **`INCOMPATIBLE_INPUT_DOMAIN`** and keeps physical mode strictly in acquisition, calibration, health monitoring, threshold alerting, and dashboard visualization—making **zero** claims of hardware-based AI classification accuracy.
