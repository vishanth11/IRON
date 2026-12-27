# Phase 7 Safe Hardware Validation Plan & Status

**Physical Hardware Execution Status:** **PENDING PHYSICAL DEVICES** (0 physical hardware observations collected on this workstation).  
**Software Simulation Status:** Verified using explicitly labeled `synthetic_test` ESP32 frames (`tests/test_phase7_pipeline.py`).

## Low-Voltage Isolated Bench Validation Matrix (To Execute Once Hardware Is Connected)

| Experiment ID | Condition | Safety Controls | Data-Source Label | Physical Status |
|---|---|---|---|---|
| `HW_VAL_01` | Baseline low-voltage idle (`<= 24 V`, no load) | Galvanic isolation, fuse, enclosure, qualified supervision | `real_hardware` | Pending |
| `HW_VAL_02` | Safe stepped resistive load within component limits | Current-limited supply, thermal cutoff | `real_hardware` | Pending |
| `HW_VAL_03` | Controlled bench surface warming (within probe rating) | Thermal limit `<= 60 degC` on bench | `real_hardware` | Pending |
| `HW_VAL_04` | Physical sensor disconnection test | Low-voltage open-circuit probe check | `real_hardware` | Pending |
| `HW_VAL_05` | USB cable unplug / communication loss & recovery | Offline SQLite persistence verified | `real_hardware` | Pending |
| `SW_SIM_01` | CRC-framed `synthetic_test` packets & disconnect/recovery | Software-only isolated test (`tmp_path` DB) | `synthetic_test` | **Passed** |

*Strict Separation Rule:* `real_hardware`, `replay`, `public_dataset`, and `synthetic_test` rows are permanently tagged in `hardware_measurements.acquisition_source` and never mixed.
