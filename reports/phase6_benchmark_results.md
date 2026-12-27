# Phase 6 CPU, Latency & Memory Benchmark Results

**Environment:** `Development workstation (Windows CPU)` — `Windows-11-10.0.26300-SP0`, `AMD64`, `16` logical CPUs, `Python 3.12.10`, `torch 2.16.0+cpu`.  
**Source Data:** `reports/phase6/benchmark_results.csv`, `reports/phase6/phase6_summary.json`.

> [!WARNING]
> All measurements below were captured on the **development workstation**, NOT on a Raspberry Pi 5. Physical device energy/power measurements are **unavailable** (`unavailable_no_physical_power_meter`).

## 1. Backend Inference Benchmarks (`batch_size = 1`, `300` warm repeats after `30` warmups)

| Backend | Artifact Size | Load (ms) | First Inf (ms) | Warm Median (ms) | Warm P95 (ms) | Traced Peak (KB) | RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sklearn_joblib` | `1,738 B` | `2.14` | `2.57` | `1.688` | `2.890` | `58.0` | `455.4` |
| `numpy_fp32` | `2,516 B` | `6.04` | `0.25` | **`0.071`** | **`0.107`** | `311.7` | `455.5` |
| `numpy_int8` | **`1,697 B`** | `11.25` | `0.20` | `0.075` | `0.156` | `322.6` | `455.4` |
| `torchscript_fp32` | `12,248 B` | `117.10` | `1.45` | `0.487` | `1.023` | `1,297.9` | `457.0` |
| `torchscript_int8_dynamic` | `16,102 B` | `168.83` | `1.29` | `0.601` | `1.323` | `1,504.4` | `457.3` |

## 2. Pipeline Component Optimizations
- **Preprocessing (`StandardScaler` -> `PrecomputedStandardizer`):** `0.688 ms` -> `0.0079 ms` (`~87x` speedup, `0.0` numeric diff).
- **OOD Check (`IsolationForest(200)` -> vectorized `Mahalanobis`):** `41.63 ms` -> `0.397 ms` (`~105x` speedup).
- **SQLite Persistence (Phase 5 -> Phase 6):** Consolidated `4` commits per step into `1` atomic `record_step_batch` transaction.

## 3. Energy & Power Status
**Measured device power:** `Unavailable` (no USB-C/INA219/hardware power analyzer connected). Power is neither estimated from CPU% nor reported in performance tables.
