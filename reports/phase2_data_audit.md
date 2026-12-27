# Phase 2 actual dataset audit

Dataset: Distributed Transformer Monitoring by Sreshta Putchala ([Kaggle source](https://www.kaggle.com/datasets/sreshta140/ai-transformer-monitoring)).
Downloaded at UTC: 2026-12-27T13:39:09.5847153Z.
The source page labels the data-file terms as 'Data files © Original Authors'; redistribution permission is not established.

## Per-file audit

| File | Rows | Columns | Duplicate rows | Duplicate timestamps | Conflicting duplicate-time groups | Timestamp range | Median interval (min) | Gaps >24h |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| CurrentVoltage.csv | 19352 | 11 | 32 | 437 | 405 | 2019-06-25T13:06:00 to 2020-04-14T00:30:00 | 15.0 | 18 |
| Overview.csv | 20316 | 8 | 574 | 940 | 363 | 2019-06-25T13:06:00 to 2020-04-14T00:30:00 | 15.0 | 19 |
| Power.csv | 19309 | 10 | 429 | 438 | 9 | 2019-06-25T13:06:00 to 2020-04-14T00:30:00 | 15.0 | 18 |
| PowerFactor.csv | 19308 | 16 | 1 | 431 | 430 | 2019-06-25T12:39:00 to 2020-04-14T00:30:00 | 15.0 | 18 |
| TotalPower.csv | 19248 | 9 | 393 | 406 | 13 | 2019-06-27T10:51:00 to 2020-04-14T00:30:00 | 15.0 | 17 |

### CurrentVoltage.csv

Columns: `DeviceTimeStamp`, `VL1`, `VL2`, `VL3`, `IL1`, `IL2`, `IL3`, `VL12`, `VL23`, `VL31`, `INUT`

Data types: `{"DeviceTimeStamp": "str", "IL1": "float64", "IL2": "float64", "IL3": "float64", "INUT": "float64", "VL1": "float64", "VL12": "float64", "VL2": "float64", "VL23": "float64", "VL3": "float64", "VL31": "float64"}`

Missing counts: `{"DeviceTimeStamp": 0, "IL1": 0, "IL2": 0, "IL3": 0, "INUT": 0, "VL1": 0, "VL12": 0, "VL2": 0, "VL23": 0, "VL3": 0, "VL31": 0}`

Duplicate rows: 32; duplicate timestamps: 437; conflicting duplicate-time groups: 405.

Sampling interval distribution (top 20 minutes): `{"0.0": 437, "1.0": 931, "10.0": 55, "11.0": 47, "12.0": 73, "13.0": 95, "14.0": 120, "15.0": 16700, "16.0": 99, "17.0": 72, "18.0": 40, "19.0": 21, "2.0": 55, "3.0": 67, "4.0": 46, "5.0": 63, "6.0": 50, "7.0": 53, "8.0": 45, "9.0": 47}`

Numeric min/max/mean/std:

| Field | Min | Max | Mean | Std |
|---|---:|---:|---:|---:|
| VL1 | 0 | 261.2 | 241.068 | 9.53638 |
| VL2 | 0 | 261.3 | 240.515 | 9.80113 |
| VL3 | 0 | 261.3 | 239.912 | 8.84621 |
| IL1 | 0 | 224.1 | 73.7109 | 41.2568 |
| IL2 | 0 | 253.6 | 58.9706 | 40.4639 |
| IL3 | 0 | 247.3 | 83.2266 | 43.6094 |
| VL12 | 0 | 446.5 | 379.475 | 119.963 |
| VL23 | 0 | 444.8 | 378.526 | 119.417 |
| VL31 | 0 | 447.3 | 379.969 | 120.075 |
| INUT | 0 | 145.8 | 26.3152 | 15.1033 |

Low-cardinality values and counts: `{}`

Warnings: Duplicate timestamps are present; some repeated-minute groups conflict.; One or more gaps exceed 24 hours; continuity is not established across these gaps.; Observed intervals differ from the source card's approximate 15-minute description.; Units are not declared in the available source documentation; values retain source units as unknown.

### Overview.csv

Columns: `DeviceTimeStamp`, `OTI`, `WTI`, `ATI`, `OLI`, `OTI_A`, `OTI_T`, `MOG_A`

Data types: `{"ATI": "float64", "DeviceTimeStamp": "str", "MOG_A": "float64", "OLI": "float64", "OTI": "float64", "OTI_A": "float64", "OTI_T": "float64", "WTI": "float64"}`

Missing counts: `{"ATI": 0, "DeviceTimeStamp": 0, "MOG_A": 0, "OLI": 0, "OTI": 0, "OTI_A": 0, "OTI_T": 0, "WTI": 0}`

Duplicate rows: 574; duplicate timestamps: 940; conflicting duplicate-time groups: 363.

Sampling interval distribution (top 20 minutes): `{"0.0": 940, "1.0": 1096, "10.0": 85, "11.0": 62, "12.0": 84, "13.0": 65, "14.0": 131, "15.0": 16632, "16.0": 71, "17.0": 37, "18.0": 24, "2.0": 111, "3.0": 132, "30.0": 36, "4.0": 104, "5.0": 132, "6.0": 84, "7.0": 105, "8.0": 98, "9.0": 74}`

Numeric min/max/mean/std:

| Field | Min | Max | Mean | Std |
|---|---:|---:|---:|---:|
| OTI | 0 | 250 | 30.0561 | 12.1712 |
| WTI | 0 | 1 | 0.270476 | 0.444217 |
| ATI | 0 | 44 | 27.5005 | 5.68528 |
| OLI | 36 | 100 | 70.953 | 27.6351 |
| OTI_A | 0 | 1 | 0.00497145 | 0.0703348 |
| OTI_T | 0 | 1 | 0.00231345 | 0.0480438 |
| MOG_A | 0 | 1 | 0.105976 | 0.307814 |

Low-cardinality values and counts: `{"MOG_A": {"0.0": 18163, "1.0": 2153}, "OTI_A": {"0.0": 20215, "1.0": 101}, "OTI_T": {"0.0": 20269, "1.0": 47}, "WTI": {"0.0": 14821, "1.0": 5495}}`

Warnings: Duplicate timestamps are present; some repeated-minute groups conflict.; One or more gaps exceed 24 hours; continuity is not established across these gaps.; Observed intervals differ from the source card's approximate 15-minute description.; Units are not declared in the available source documentation; values retain source units as unknown.

### Power.csv

Columns: `DeviceTimeStamp`, `WL1`, `WL2`, `WL3`, `VAL1`, `VAL2`, `VAL3`, `RVAL1`, `RVAL2`, `RVAL3`

Data types: `{"DeviceTimeStamp": "str", "RVAL1": "float64", "RVAL2": "float64", "RVAL3": "float64", "VAL1": "float64", "VAL2": "float64", "VAL3": "float64", "WL1": "float64", "WL2": "float64", "WL3": "float64"}`

Missing counts: `{"DeviceTimeStamp": 0, "RVAL1": 0, "RVAL2": 0, "RVAL3": 0, "VAL1": 0, "VAL2": 0, "VAL3": 0, "WL1": 0, "WL2": 0, "WL3": 0}`

Duplicate rows: 429; duplicate timestamps: 438; conflicting duplicate-time groups: 9.

Sampling interval distribution (top 20 minutes): `{"0.0": 438, "1.0": 914, "10.0": 58, "11.0": 48, "12.0": 70, "13.0": 96, "14.0": 125, "15.0": 16636, "16.0": 115, "17.0": 80, "18.0": 43, "2.0": 62, "3.0": 67, "30.0": 27, "4.0": 43, "5.0": 52, "6.0": 47, "7.0": 47, "8.0": 48, "9.0": 43}`

Numeric min/max/mean/std:

| Field | Min | Max | Mean | Std |
|---|---:|---:|---:|---:|
| WL1 | -0.2 | 48.6 | 17.2497 | 9.23054 |
| WL2 | -0.2 | 52.6 | 13.5273 | 9.02755 |
| WL3 | -0.2 | 53.8 | 19.2307 | 9.76516 |
| VAL1 | 0 | 49 | 17.3742 | 9.27671 |
| VAL2 | 0 | 53.1 | 13.7922 | 9.05172 |
| VAL3 | 0 | 54.3 | 19.6184 | 9.85791 |
| RVAL1 | -2.5 | 16.8 | 1.60086 | 1.5651 |
| RVAL2 | -0.2 | 8.9 | 2.38659 | 1.33062 |
| RVAL3 | -0.0022 | 0.0158 | 0.00352483 | 0.00202873 |

Low-cardinality values and counts: `{}`

Warnings: Duplicate timestamps are present; some repeated-minute groups conflict.; One or more gaps exceed 24 hours; continuity is not established across these gaps.; Observed intervals differ from the source card's approximate 15-minute description.; Units are not declared in the available source documentation; values retain source units as unknown.

### PowerFactor.csv

Columns: `DeviceTimeStamp`, `PFL1`, `PFL2`, `PFL3`, `Avg_PF`, `Sum_PF`, `FRQ`, `THDVL1`, `THDVL2`, `THDVL3`, `THDIL1`, `THDIL2`, `THDIL3`, `MDIL1`, `MDIL2`, `MDIL3`

Data types: `{"Avg_PF": "float64", "DeviceTimeStamp": "str", "FRQ": "float64", "MDIL1": "float64", "MDIL2": "float64", "MDIL3": "float64", "PFL1": "float64", "PFL2": "float64", "PFL3": "float64", "Sum_PF": "float64", "THDIL1": "float64", "THDIL2": "float64", "THDIL3": "float64", "THDVL1": "float64", "THDVL2": "float64", "THDVL3": "float64"}`

Missing counts: `{"Avg_PF": 0, "DeviceTimeStamp": 0, "FRQ": 0, "MDIL1": 0, "MDIL2": 0, "MDIL3": 0, "PFL1": 0, "PFL2": 0, "PFL3": 0, "Sum_PF": 0, "THDIL1": 0, "THDIL2": 0, "THDIL3": 0, "THDVL1": 0, "THDVL2": 0, "THDVL3": 0}`

Duplicate rows: 1; duplicate timestamps: 431; conflicting duplicate-time groups: 430.

Sampling interval distribution (top 20 minutes): `{"0.0": 431, "1.0": 918, "10.0": 58, "11.0": 49, "12.0": 74, "13.0": 105, "14.0": 147, "15.0": 16569, "16.0": 124, "17.0": 89, "18.0": 41, "19.0": 31, "2.0": 62, "3.0": 66, "4.0": 45, "5.0": 48, "6.0": 47, "7.0": 52, "8.0": 48, "9.0": 44}`

Numeric min/max/mean/std:

| Field | Min | Max | Mean | Std |
|---|---:|---:|---:|---:|
| PFL1 | -0.98 | 1 | 0.986486 | 0.0248575 |
| PFL2 | -0.96 | 1 | 0.971039 | 0.0314867 |
| PFL3 | -0.95 | 1 | 0.974902 | 0.0274306 |
| Avg_PF | -0.96 | 1 | 0.982324 | 0.025389 |
| Sum_PF | -164.4 | 35.2 | 4.82005 | 21.7065 |
| FRQ | 0 | 50.2 | 49.9357 | 0.806603 |
| THDVL1 | 0 | 6.2 | 1.82286 | 0.565842 |
| THDVL2 | 0 | 6.5 | 1.80433 | 0.585585 |
| THDVL3 | 0 | 6.3 | 1.83052 | 0.57621 |
| THDIL1 | 0 | 30.6 | 11.2456 | 6.124 |
| THDIL2 | 0 | 65.9 | 11.6492 | 6.04009 |
| THDIL3 | 0 | 33.1 | 8.65344 | 4.52178 |
| MDIL1 | 0 | 234 | 149.009 | 48.743 |
| MDIL2 | 0 | 234.7 | 129.035 | 62.8183 |
| MDIL3 | 0 | 230.5 | 160.757 | 61.3515 |

Low-cardinality values and counts: `{"FRQ": {"0.0": 5, "49.6": 12, "49.7": 108, "49.8": 1223, "49.9": 7547, "50.0": 9977, "50.1": 415, "50.2": 21}}`

Warnings: Duplicate timestamps are present; some repeated-minute groups conflict.; One or more gaps exceed 24 hours; continuity is not established across these gaps.; Observed intervals differ from the source card's approximate 15-minute description.; Units are not declared in the available source documentation; values retain source units as unknown.

### TotalPower.csv

Columns: `DeviceTimeStamp`, `KWH`, `KWH_I`, `KVARH`, `KW`, `KVA`, `KVAR`, `MPD`, `MKVAD`

Data types: `{"DeviceTimeStamp": "str", "KVA": "float64", "KVAR": "float64", "KVARH": "float64", "KW": "float64", "KWH": "float64", "KWH_I": "float64", "MKVAD": "float64", "MPD": "float64"}`

Missing counts: `{"DeviceTimeStamp": 0, "KVA": 0, "KVAR": 0, "KVARH": 0, "KW": 0, "KWH": 0, "KWH_I": 0, "MKVAD": 0, "MPD": 0}`

Duplicate rows: 393; duplicate timestamps: 406; conflicting duplicate-time groups: 13.

Sampling interval distribution (top 20 minutes): `{"0.0": 406, "1.0": 907, "10.0": 50, "11.0": 61, "12.0": 73, "13.0": 127, "14.0": 158, "15.0": 16474, "16.0": 137, "17.0": 101, "18.0": 42, "19.0": 40, "2.0": 51, "3.0": 64, "4.0": 49, "5.0": 44, "6.0": 47, "7.0": 55, "8.0": 43, "9.0": 49}`

Numeric min/max/mean/std:

| Field | Min | Max | Mean | Std |
|---|---:|---:|---:|---:|
| KWH | 0 | 346072 | 162740 | 109131 |
| KWH_I | -54.501 | 33000.5 | 17.9768 | 300.705 |
| KVARH | 0 | 350124 | 164582 | 110393 |
| KW | -0.842 | 142.147 | 50.2739 | 27.0185 |
| KVA | 0 | 142.898 | 50.9187 | 27.1801 |
| KVAR | -0.214 | 27.042 | 7.65624 | 3.85636 |
| MPD | 0 | 134.8 | 95.3093 | 32.7349 |
| MKVAD | 0 | 135.7 | 95.9217 | 32.9179 |

Low-cardinality values and counts: `{}`

Warnings: Duplicate timestamps are present; some repeated-minute groups conflict.; One or more gaps exceed 24 hours; continuity is not established across these gaps.; Observed intervals differ from the source card's approximate 15-minute description.; Units are not declared in the available source documentation; values retain source units as unknown.

Original files are unchanged.

## Cross-file alignment

Unique exact timestamps shared by all five files: **18324**.
After collapsing repeated minute records with numeric means and max for binary indicators: electrical timestamp union **19414**, thermal/condition timestamps **19376**, paired timestamps **18766**, all-five exact timestamps **18324**.
The exact paired counts are timestamp availability counts, not model-ready sample counts. Conflicting duplicate-minute records require the declared aggregation policy and quality flag before training.

## Target candidate and limits

A conservative target candidate is `recorded_oti_alarm_or_trip_at_timestamp`, formed from source-documented `OTI_A` OR `OTI_T`. On the all-five exact timestamp population: {'no_recorded_oti_alarm_or_trip': 18268, 'recorded_oti_alarm_or_trip': 56}.
The negative class means no recorded OTI alarm/trip, not verified normal operation. `OTI_A`, `OTI_T`, `OTI`, and `MOG_A` must be excluded from predictors for this target pending further semantic checks; `OTI` is excluded as a likely direct threshold proxy. This remains retrospective state classification, not future-risk prediction.
Alarm positives are concentrated in the earlier recording period; see `positive_by_month` in the JSON report. A chronological split may leave later test periods without positive cases, so supervised evaluation feasibility must be established before model training.

## Units and cadence

The source card says updates were every 15 minutes, and the observed median interval is 15 minutes. Actual files contain one-minute intervals, duplicate minute timestamps, and gaps longer than 24 hours. This contradicts a simple regular 15-minute assumption. No units are declared for measurements, so they remain unknown. OTI/WTI/ATI/OLI are treated as indicators, not Celsius temperatures.

![Observed interval frequencies](figures/sampling_interval_frequencies.png)
