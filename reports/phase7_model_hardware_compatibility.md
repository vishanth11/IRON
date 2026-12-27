# Phase 7 Model-to-Hardware Compatibility Assessment

**Reference Model:** `thermal_only__logistic_regression__seed42` (and `multimodal__logistic_regression__seed42` comparison)  
**Training Domain:** Kaggle *Distributed Transformer Monitoring* (`15`-minute median telemetry, undocumented units, `OTI_A`/`OTI_T` binary target).

---

## 1. Feature Compatibility Matrix

| Model Input | Training Semantics & Units | Typical Physical Bench Sensor | Compatible Directly? | Runtime Policy |
|---|---|---|---|---|
| `Overview:WTI` | Binary `{0, 1}` winding indicator (constant `0.0` in train/val) | Continuous surface temperature (`degC`) | **NO** | Never substitute `degC` for binary `WTI`; reject incompatible input |
| `Overview:ATI` | Numeric ambient indicator (`0–44`, unit unconfirmed) | Ambient sensor (`degC`) | **UNCONFIRMED** | Unit and scaling range unverified against Kaggle telemetry |
| `Overview:OLI` | Numeric oil-level indicator (`38–100`, unit unconfirmed) | **No oil-level sensor in low-voltage bench setup** | **NO** | Cannot fabricate or substitute `OLI`; AI inference blocked when missing |
| `CurrentVoltage:*`, `Power:*`, `PowerFactor:*`, `TotalPower:*` (42 features) | 3-phase voltages, currents, THD, cumulative kWh/kVArh, PF | Single-channel / low-voltage bench V, I, surface T | **NO** | Missing 3-phase harmonics, cumulative counters, and different voltage/current scales |

---

## 2. Domain-Compatibility Decision (Section 10 & Section 12)

1. **Strict Semantic Guard (`ModelHardwareCompatibilityGuard`):** Because the Kaggle-trained classifier requires `Overview:WTI` (binary indicator) and `Overview:OLI` (oil-level indicator) with undocumented units, **raw physical low-voltage bench measurements (`voltage_v`, `current_a`, `surface_temp_c`, `ambient_temp_c`) MUST NOT be fed directly into the Kaggle classifier**.
2. **Active Physical Mode Behavior:** When operating in `real_hardware` or `synthetic_test` bench sensor mode, the system executes **full acquisition, packet validation, calibration correction, device health monitoring, threshold/trend alerting, SQLite logging, and dashboard visualization**, while marking AI inference as **`INCOMPATIBLE_INPUT_DOMAIN`** (never claiming hardware AI accuracy!).
3. **Compatible AI Execution:** The Kaggle-trained edge AI model continues executing on validated compatible streams (`replay` mode on Kaggle-compatible recordings, or future domain-matched telemetry).
4. **Future Retraining Path (Phase 8):** Once safe low-voltage physical bench recordings accumulate across verified operating regimes, a dedicated hardware-domain model must be trained and evaluated on `real_hardware` labels rather than reusing public-dataset indicator weights.
