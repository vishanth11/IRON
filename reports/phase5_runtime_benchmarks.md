# Phase 5 Runtime Benchmarks

**Source:** Executed via `python -m src.runtime.phase5_runner` across 4 configured scenarios (`115` total records, `112` valid predictions, `3` rejected windows, `28` alerts persisted to `data/monitoring.db`).  
**Raw Data:** `reports/phase5/runtime_benchmarks.csv`, `reports/phase5/phase5_demo_summary.json`.

> [!NOTE]
> All throughput figures reflect accelerated recorded-data replay on the development CPU, **not** physical sensor acquisition or edge-device benchmarks.

## Measured Per-Scenario Stage Latencies

| Scenario | Records | Valid Preds | Rejected | Alerts | Inf Median (ms) | Postproc Median (ms) | DB Write Median (ms) | E2E Median (ms) | E2E P95 (ms) | RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scenario_a_normal_validation` | 49 | 49 | 0 | 10 | 1.920 | 120.439 | 51.619 | 207.570 | 261.193 | 172.20 |
| `scenario_b_alarm_transition_validation` | 17 | 17 | 0 | 5 | 1.782 | 117.370 | 51.471 | 202.865 | 220.522 | 177.40 |
| `scenario_c_conflicting_quality_validation` | 20 | 18 | 2 | 5 | 1.744 | 118.836 | 51.438 | 206.977 | 230.109 | 178.71 |
| `scenario_d_test_alarm_cluster` | 29 | 28 | 1 | 8 | 1.749 | 120.903 | 51.918 | 208.505 | 254.841 | 180.51 |

## Optimization Targets Identified for Phase 6
- **Model inference itself is ~`1.7–1.9 ms`**, whereas **postprocessing is ~`117–121 ms`** due to single-row `IsolationForest(n_estimators=200).score_samples()` overhead in scikit-learn.
- **Database writes take ~`51.5 ms`** per step because prediction, snapshot, and event commits occur in separate SQLite transactions. Batching step persistence into one transaction and replacing 200-tree `IsolationForest` with vectorized Mahalanobis/lightweight OOD scoring are prime Phase 6 edge-optimization targets.
