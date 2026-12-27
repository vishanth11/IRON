# Phase 3 readiness audit

**Status: READY FOR A LIMITED, FIXED-CONFIGURATION CLASSICAL COMPARISON; NOT READY FOR DEEP LEARNING OR BROAD GENERALIZATION CLAIMS.**

This audit is based on the five original CSVs downloaded from Kaggle, preserved in `data/raw/distributed_transformer_monitoring/`, and inspected before model training. Source: Sreshta Putchala, *Distributed Transformer Monitoring*, Kaggle version 1. The page describes the data as IoT records with approximate 15-minute updates and labels OTI/WTI/ATI/OLI as indicators; it does not establish their physical units. The page describes OTI_A as an oil-temperature-indicator alarm and OTI_T as its trip. The displayed license text is “Data files © Original Authors”; redistribution rights are not confirmed.

## 1. Phase 2 artifacts verified

| Artifact | Finding |
|---|---|
| Raw dataset | All five named CSVs are present and unchanged after extraction |
| Dataset manifest | Source attribution, version, UTC download time, file sizes, and SHA-256 hashes recorded |
| Dataset schema | Actual 54 source columns recorded; units remain unknown where source documentation does not establish them |
| Data quality | Per-file null, duplicate, timestamp, interval, numeric-summary, and indicator-value audit generated |
| Canonical paired table | 18,324 exact all-five timestamp rows after duplicate-minute aggregation |
| Feature sets | 42 electrical telemetry columns; 3 conservative thermal/condition columns (WTI, ATI, OLI) |
| Target | `OTI_A OR OTI_T` within a minute after max aggregation; negative means no recorded alarm/trip, not verified normal condition |
| Leakage audit | Alarm/trip source fields excluded; OTI excluded as a likely threshold proxy; MOG_A excluded because its alarm semantics are not established |
| Temporal split | Chronological date periods recorded in `reports/paired_population_manifest.json`; no random row splitting |
| Existing tests | 12 tests passed before actual-data integration; actual-data integration tests are being added |

## 2. Actual observations and class distribution

| Quantity | Observed result |
|---|---:|
| CurrentVoltage rows | 19,352 |
| Overview rows | 20,316 |
| Power rows | 19,309 |
| PowerFactor rows | 19,308 |
| TotalPower rows | 19,248 |
| Unique electrical timestamps (union of four electrical files) | 19,414 |
| Unique Overview timestamps | 19,376 |
| Paired electrical/thermal-condition timestamps | 18,766 |
| Exact timestamps present in all five files | 18,324 |
| Model-eligible rows after excluding conflicting duplicate-minute groups | 17,647 |
| Positive labels in the model-eligible paired population | 56 |
| Negative labels (“no recorded OTI alarm or trip”) | 17,591 |

No transformer ID, device ID, or session ID column is present. The data are treated as one time-indexed monitoring source; derived segments separated by long gaps are not treated as independent transformers or sessions.

## 3. Sampling and duplicate findings

The observed median sampling interval is 15 minutes, matching the source card's approximate description, but the files also contain one-minute intervals, repeated minute timestamps, and gaps longer than 24 hours. Each file has repeated timestamp groups, including conflicting readings. The pipeline collapses repeated minute records using means for numeric telemetry and maximum for documented binary indicator states, and records duplicate/conflict flags. The 677 paired timestamps with any conflicting duplicate-minute group are excluded from the primary model population; all 56 positive labels remain in the quality-filtered population.

The table above describes the exact all-five paired set. Detailed per-file distributions and warnings are in `reports/phase2_data_audit.md` and `reports/dataset_quality.json`.

## 4. Target integrity and feature availability

The only defensible supervised target currently identified is a retrospective recorded-state label: `recorded_oti_alarm_or_trip = 1` when OTI_A or OTI_T is active in that minute. It does not establish a physical transformer fault, future risk, or verified normal operation.

The 56 positive paired observations are concentrated from July through September 2019. The declared chronological periods contain 23 training positives, 3 validation positives, and 30 test positives. Validation is too small for meaningful broad hyperparameter search. Use fixed, modest classical models, treat validation-based selection as highly uncertain, and report per-class limitations. The test period is the remaining chronology and must not be used to choose thresholds or configurations.

Electrical-only features: 42 verified-by-file electrical/power telemetry columns, with many field meanings and all units still unknown. Thermal/condition-only features: WTI, ATI, and OLI as source-described indicators; no Celsius interpretation. Multimodal features: the same 45 features on the same paired sample IDs. OTI_A and OTI_T are target sources and excluded; OTI is excluded as a likely target proxy; MOG_A is excluded from the target experiment because its state semantics are not confirmed.

## 5. Model eligibility decision

Supervised binary classification is technically supported by documented alarm/trip states, but positive support is sparse and time-clustered. Classical baselines are eligible for a cautious exploratory comparison. Deep learning is **not justified**: the task is tabular, the source has low-rate/irregular telemetry rather than high-resolution waveforms, only 23 positives occur before validation, validation has 3 positives, and there is only one monitoring source.

No RUL or short-horizon risk target is supported. No conclusion about physical fault diagnosis or broad transformer generalization is permitted.
