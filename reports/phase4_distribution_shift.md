# Phase 4 Temporal Distribution Shift Analysis

**Reference Segment:** `train` (`2019-06-27` to `2019-07-15`, `n = 869`)  
**Comparison Segments:** `validation` (`2019-07-16` to `2019-08-15`, `n = 2,216`), rolling sub-segments, and unlabeled `test` covariates (`2019-08-16` to `2020-04-14`, `n = 14,562`, `test_labels_used = false`).  
**Artifacts:** `reports/phase4/distribution_shift/train_vs_validation_feature_shift.csv`, `rolling_train_val_segment_shift.csv`, `train_vs_test_covariate_only_shift.csv`.

> [!NOTE]
> Statistical distribution shift measures changes in recorded telemetry distributions over time; it is **not proof of physical transformer degradation**.

---

## 1. Train vs Validation Feature Shift (Top Shifted Features)

| Feature | Train Mean | Validation Mean | KS Statistic | PSI | JS Divergence (bits) |
|---|---:|---:|---:|---:|---:|
| `TotalPower:KWH` | `376.93` | `29,402.52` | `1.000` | `13.22` | `0.758` |
| `TotalPower:KVARH` | `386.69` | `29,765.51` | `1.000` | `13.22` | `0.758` |
| `TotalPower:KWH_I` | `3.01` | `17.89` | `0.778` | `10.82` | `0.580` |
| `TotalPower:KW` | `11.94` | `68.60` | `0.783` | `10.82` | `0.585` |
| `TotalPower:KVA` | `12.19` | `69.41` | `0.781` | `10.80` | `0.582` |
| `CurrentVoltage:IL1` | `18.44` | `98.21` | `0.772` | `9.99` | `0.529` |
| `PowerFactor:Sum_PF` | `-39.94` | `10.02` | `0.764` | `9.29` | `0.546` |
| `CurrentVoltage:INUT` | `4.66` | `27.17` | `0.772` | `6.24` | `0.539` |
| `CurrentVoltage:VL3` | `241.70` | `231.86` | `0.622` | `5.05` | `0.398` |
| `CurrentVoltage:VL2` | `241.87` | `230.04` | `0.722` | `4.96` | `0.484` |

---

## 2. Key Shift Mechanisms Identified

1. **Monotonic cumulative counters (`KWH`, `KVARH`):** `KS = 1.0` (`PSI = 13.22`) occurs deterministically because cumulative energy counters never reset between splits. Using raw cumulative counters as predictors guarantees distribution shift across every future deployment window.
2. **Operating-load regime shift:** Mean active power (`TotalPower:KW`) increased `~5.7x` from `11.94` in training to `68.60` in validation, explaining why `multimodal__logistic_regression` drifted to extreme negative decision margins (`-20` to `-48`) on validation!
3. **Rolling segment stability (`train + validation`, 4 equal chronological segments):** Segments 1, 2, and 3 relative to Segment 0 show sustained mean PSI of `3.62`, `3.88`, and `3.73` (`max PSI = 13.45` on `TotalPower:KWH`).
4. **Unlabeled test-period shift (`train` vs `test` features only):** Confirms continued monotonic drift of `KWH`/`KVARH` (`mean KWH > 160,000` in full dataset) and emergence of `Overview:WTI = 1.0` (`5,102` rows in test vs `0` in train/validation).

**Generated Figure:** `reports/phase4/distribution_shift/top_shifted_features_psi.png`.
