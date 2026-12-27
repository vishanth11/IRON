# Phase 5 Runtime Performance Benchmarks

Measurements reflect accelerated sequential recorded-data replay on the development CPU with SQLite WAL persistence. Replay throughput does **not** represent physical hardware sensor acquisition rates.

| Scenario | Records | Valid Preds | Rejected | Alerts | Inf Median (ms) | E2E Median (ms) | E2E P95 (ms) | Replay Rec/s | Peak Traced MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scenario_a_normal_validation` | 49 | 49 | 0 | 10 | 1.920 | 207.570 | 261.193 | 4.65 | 23.84 |
| `scenario_b_alarm_transition_validation` | 17 | 17 | 0 | 5 | 1.782 | 202.865 | 220.522 | 4.80 | 28.15 |
| `scenario_c_conflicting_quality_validation` | 20 | 18 | 2 | 5 | 1.744 | 206.977 | 230.109 | 5.18 | 28.15 |
| `scenario_d_test_alarm_cluster` | 29 | 28 | 1 | 8 | 1.749 | 208.505 | 254.841 | 4.93 | 28.15 |
