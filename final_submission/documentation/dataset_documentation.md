# Dataset Documentation

- **Dataset:** *Distributed Transformer Monitoring* (Sreshta Putchala, Kaggle v1)
- **Raw Files (`data/raw/distributed_transformer_monitoring/`):** `CurrentVoltage.csv` (`19,352` rows), `Overview.csv` (`20,316`), `Power.csv` (`19,309`), `PowerFactor.csv` (`19,308`), `TotalPower.csv` (`19,248`).
- **Paired Table (`data/processed/distributed_transformer_paired.csv`):** `18,324` exact minute-aligned rows; `17,647` quality-eligible (`677` conflicting duplicate-minute rows flagged/excluded).
- **Target:** `recorded_oti_alarm_or_trip = (OTI_A > 0) OR (OTI_T > 0)` (`56` positives: `23` train, `3` val, `30` test). Negative = no recorded alarm/trip, not verified physical normal operation.
- **Units & Semantics:** Physical units are unconfirmed by source documentation; `WTI` is binary `{0, 1}` (constant `0.0` in train/val); `OTI`, `OTI_A`, `OTI_T`, and `MOG_A` are excluded from predictors.
- **License Note:** Source displays "Data files © Original Authors"; raw files are preserved unchanged and not redistributed in `final_submission/`.
