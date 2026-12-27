"""Reproducible audit of the five-file Distributed Transformer Monitoring source."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

from src.acquisition.dataset_adapter import EXPECTED_FILES

DATASET_NAME = "Distributed Transformer Monitoring"
CREATOR = "Sreshta Putchala"
SOURCE_URL = "https://www.kaggle.com/datasets/sreshta140/ai-transformer-monitoring"
TIMESTAMP = "DeviceTimeStamp"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_audit(name: str, frame: pd.DataFrame) -> dict[str, Any]:
    if TIMESTAMP not in frame:
        raise ValueError(f"{name} does not contain the verified common timestamp column {TIMESTAMP}")
    times = pd.to_datetime(frame[TIMESTAMP], errors="coerce")
    ordered = times.dropna().sort_values()
    delta = ordered.diff().dt.total_seconds().div(60).dropna()
    duplicate_groups = frame.assign(_timestamp=times).groupby("_timestamp", dropna=False)
    conflicting_groups = sum(
        1 for _, group in duplicate_groups if len(group) > 1 and
        len(group.drop(columns=["_timestamp"]).drop_duplicates()) > 1
    )
    numeric = frame.select_dtypes(include="number")
    categorical = frame.select_dtypes(exclude="number").drop(columns=[TIMESTAMP], errors="ignore")
    summary = {}
    for column in numeric:
        series = numeric[column]
        summary[column] = {"min": float(series.min()), "max": float(series.max()),
                           "mean": float(series.mean()), "std": float(series.std())}
    unique_indicators = {column: {str(value): int(count) for value, count in
                                  frame[column].value_counts(dropna=False).items()}
                         for column in frame.columns if frame[column].nunique(dropna=False) <= 12
                         and column != TIMESTAMP}
    warnings = []
    if frame[TIMESTAMP].isna().any():
        warnings.append("Unparseable timestamps are present.")
    if times.duplicated().sum():
        warnings.append("Duplicate timestamps are present; some repeated-minute groups conflict.")
    if not delta.empty and (delta > 1440).any():
        warnings.append("One or more gaps exceed 24 hours; continuity is not established across these gaps.")
    if not delta.empty and (delta != 15).any():
        warnings.append("Observed intervals differ from the source card's approximate 15-minute description.")
    warnings.append("Units are not declared in the available source documentation; values retain source units as unknown.")
    return {
        "filename": name,
        "rows": int(len(frame)),
        "columns_count": int(len(frame.columns)),
        "columns": list(map(str, frame.columns)),
        "dtypes": {str(column): str(dtype) for column, dtype in frame.dtypes.items()},
        "missing_values": {str(column): int(count) for column, count in frame.isna().sum().items()},
        "duplicate_rows": int(frame.duplicated().sum()),
        "duplicate_timestamps": int(times.duplicated().sum()),
        "conflicting_duplicate_timestamp_groups": int(conflicting_groups),
        "timestamp_range": {"start": None if ordered.empty else ordered.iloc[0].isoformat(),
                            "end": None if ordered.empty else ordered.iloc[-1].isoformat()},
        "sampling_interval_minutes": {
            "count": int(delta.size),
            "min": None if delta.empty else float(delta.min()),
            "median": None if delta.empty else float(delta.median()),
            "max": None if delta.empty else float(delta.max()),
            "counts_top_20": {str(k): int(v) for k, v in delta.value_counts().head(20).items()},
            "gaps_over_24h": int((delta > 1440).sum()),
        },
        "numeric_summary": summary,
        "unique_values_for_low_cardinality_fields": unique_indicators,
        "categorical_unique_values": {str(column): [str(x) for x in categorical[column].dropna().unique()]
                                       for column in categorical.columns},
        "unit_status": "unknown_not_documented",
        "warnings": warnings,
    }


def _unique_timestamps(frame: pd.DataFrame) -> set[pd.Timestamp]:
    return {pd.Timestamp(value) for value in pd.to_datetime(frame[TIMESTAMP], errors="coerce").dropna().unique()}


def _aggregate_minute(frame: pd.DataFrame, *, binary_columns: set[str]) -> pd.DataFrame:
    local = frame.copy()
    local[TIMESTAMP] = pd.to_datetime(local[TIMESTAMP], errors="coerce")
    numeric = [column for column in local.select_dtypes(include="number").columns]
    rules = {column: ("max" if column in binary_columns else "mean") for column in numeric}
    return local.groupby(TIMESTAMP, as_index=False, sort=True).agg(rules)


def _overlap_report(frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    timestamps = {name: _unique_timestamps(frame) for name, frame in frames.items()}
    names = list(frames)
    pairs = {}
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            common = timestamps[left] & timestamps[right]
            union = timestamps[left] | timestamps[right]
            pairs[f"{left}__{right}"] = {
                "left_unique_timestamps": len(timestamps[left]),
                "right_unique_timestamps": len(timestamps[right]),
                "exact_shared_timestamps": len(common),
                "jaccard_overlap": None if not union else len(common) / len(union),
                "overlap_start": None if not common else min(common).isoformat(),
                "overlap_end": None if not common else max(common).isoformat(),
            }
    return {"pairwise": pairs,
            "unique_timestamp_counts": {name: len(values) for name, values in timestamps.items()},
            "all_five_exact_shared_timestamps": len(set.intersection(*timestamps.values()))}


def run_primary_audit(data_dir: str | Path = "data/raw/distributed_transformer_monitoring",
                      reports_dir: str | Path = "reports", *,
                      downloaded_at_utc: str | None = None) -> dict[str, Any]:
    data_root, report_root = Path(data_dir), Path(reports_dir)
    missing = [name for name in EXPECTED_FILES if not (data_root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Primary dataset files missing: {missing}")
    frames = {name: pd.read_csv(data_root / name) for name in EXPECTED_FILES}
    file_audits = {name: _file_audit(name, frame) for name, frame in frames.items()}
    overlap = _overlap_report(frames)
    aggregate = {name: _aggregate_minute(frame, binary_columns={"WTI", "OTI_A", "OTI_T", "MOG_A"})
                 for name, frame in frames.items()}
    electrical_names = ["CurrentVoltage.csv", "Power.csv", "PowerFactor.csv", "TotalPower.csv"]
    electrical_timestamps = set.union(*(_unique_timestamps(aggregate[name]) for name in electrical_names))
    thermal_timestamps = _unique_timestamps(aggregate["Overview.csv"])
    paired = electrical_timestamps & thermal_timestamps
    exact_all = set.intersection(*(_unique_timestamps(aggregate[name]) for name in EXPECTED_FILES))
    overview = aggregate["Overview.csv"].set_index(TIMESTAMP)
    paired_overview = overview.loc[overview.index.intersection(exact_all)]
    target = (paired_overview["OTI_A"].fillna(0).gt(0) | paired_overview["OTI_T"].fillna(0).gt(0)).astype("int8")
    target_counts = {"no_recorded_oti_alarm_or_trip": int((target == 0).sum()),
                     "recorded_oti_alarm_or_trip": int((target == 1).sum())}
    all_overview_target = (overview["OTI_A"].fillna(0).gt(0) | overview["OTI_T"].fillna(0).gt(0)).astype("int8")
    all_overview_counts = {"no_recorded_oti_alarm_or_trip": int((all_overview_target == 0).sum()),
                           "recorded_oti_alarm_or_trip": int((all_overview_target == 1).sum())}
    monthly_counts = target.groupby(target.index.to_period("M")).value_counts().unstack(fill_value=0)
    target_by_month = {str(month): {str(label): int(count) for label, count in row.items()}
                       for month, row in monthly_counts.iterrows()}
    summary = {
        "status": "audited_actual_files",
        "dataset_name": DATASET_NAME,
        "creator": CREATOR,
        "source_url": SOURCE_URL,
        "source_version": "Version 1 (Kaggle page)",
        "downloaded_at_utc": downloaded_at_utc,
        "license_or_terms": "Kaggle page states 'Data files © Original Authors'; no standard redistribution license was confirmed.",
        "files": file_audits,
        "cross_file_overlap": overlap,
        "modality_availability_after_minute_aggregation": {
            "unique_electrical_timestamps": len(electrical_timestamps),
            "unique_thermal_condition_timestamps": len(thermal_timestamps),
            "electrical_only_timestamps": len(electrical_timestamps - thermal_timestamps),
            "thermal_only_timestamps": len(thermal_timestamps - electrical_timestamps),
            "paired_electrical_thermal_timestamps": len(paired),
            "all_five_file_exact_timestamps": len(exact_all),
        },
        "verified_source_alarm_target_candidate": {
            "name": "recorded_oti_alarm_or_trip_at_timestamp",
            "source_fields": ["OTI_A", "OTI_T"],
            "definition": "1 if OTI_A or OTI_T is 1 in the minute; otherwise 0. Zero means no recorded OTI alarm/trip, not verified normal transformer operation.",
            "counts_on_all_five_exact_timestamp_population": target_counts,
            "counts_on_overview_timestamps": all_overview_counts,
            "positive_by_month": target_by_month,
            "status": "candidate_target_requires_temporal_feasibility_and_leakage_review",
        },
        "unit_and_semantic_notes": [
            "The Kaggle data card describes OTI, WTI, ATI, and OLI as indicators; it does not establish degrees Celsius or other physical units.",
            "OTI_A is described as an oil-temperature-indicator alarm and OTI_T as an oil-temperature-indicator trip.",
            "MOG_A is described as a magnetic oil gauge indicator; it is not assumed to be a confirmed alarm target.",
            "Power-file channel meanings and all measurement units require additional source documentation; raw names are retained.",
            "Intervals and duplicate timestamps are audited from minute-resolution timestamp strings; repeated records can conflict.",
        ],
    }
    report_root.mkdir(parents=True, exist_ok=True)
    figures_dir = report_root / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    (report_root / "dataset_quality.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    mapping_path = Path("configs/dataset_mapping.yaml")
    mapping_config = yaml.safe_load(mapping_path.read_text(encoding="utf-8")) if mapping_path.exists() else {}
    file_mappings = mapping_config.get("files", {})
    field_metadata = mapping_config.get("field_metadata", {})
    schema_fields = {}
    for name, frame in frames.items():
        schema_fields[name] = []
        for column in frame.columns:
            meta = field_metadata.get(column, {})
            schema_fields[name].append({
                "original_column": column,
                "canonical_column": file_mappings.get(name, {}).get(column, column),
                "data_type": str(frame[column].dtype),
                "unit": meta.get("unit", "unknown"),
                "modality": meta.get("modality", "unverified_source_field"),
                "meaning": meta.get("meaning", "not established from available source documentation"),
                "semantic_status": meta.get("semantic_status", "unverified"),
                "missing_count": int(frame[column].isna().sum()),
                "ml_feature_eligible": column not in {"DeviceTimeStamp", "OTI_A", "OTI_T"},
                "target_eligible": column in {"OTI_A", "OTI_T"},
                "missing_value_policy": "retain missingness; no imputation applied during audit",
            })
    (report_root / "dataset_schema.json").write_text(json.dumps({
        "status": "verified_actual_file_columns",
        "timestamp_column": TIMESTAMP,
        "files": schema_fields,
        "unit_status": "unknown_not_documented",
        "notes": summary["unit_and_semantic_notes"],
    }, indent=2, default=str), encoding="utf-8")
    manifest_files = [{"filename": name, "size_bytes": (data_root / name).stat().st_size,
                       "sha256": sha256(data_root / name)} for name in EXPECTED_FILES]
    (report_root / "dataset_manifest.json").write_text(json.dumps({
        "dataset_name": DATASET_NAME, "creator": CREATOR, "source_url": SOURCE_URL,
        "source_version": "Version 1", "download_date_utc": downloaded_at_utc,
        "imported_at_utc": datetime.now(timezone.utc).isoformat(),
        "license_or_terms": summary["license_or_terms"], "files": manifest_files,
        "status": "downloaded_and_hashed",
    }, indent=2), encoding="utf-8")
    intervals = {name: audit["sampling_interval_minutes"]["counts_top_20"] for name, audit in file_audits.items()}
    fig, ax = plt.subplots(figsize=(11, 5))
    for name, counts in intervals.items():
        x = [float(value) for value in counts]
        y = list(counts.values())
        ax.plot(x, y, marker=".", linewidth=1, label=name)
    ax.set(title="Observed timestamp interval frequencies by source file", xlabel="Interval (minutes)", ylabel="Count")
    ax.set_xscale("symlog", linthresh=1)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figures_dir / "sampling_interval_frequencies.png", dpi=160)
    plt.close(fig)
    lines = [
        "# Phase 2 actual dataset audit", "",
        f"Dataset: {DATASET_NAME} by {CREATOR} ([Kaggle source]({SOURCE_URL})).",
        f"Downloaded at UTC: {downloaded_at_utc or 'not recorded'}.",
        "The source page labels the data-file terms as 'Data files © Original Authors'; redistribution permission is not established.", "",
        "## Per-file audit", "",
        "| File | Rows | Columns | Duplicate rows | Duplicate timestamps | Conflicting duplicate-time groups | Timestamp range | Median interval (min) | Gaps >24h |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for name, audit in file_audits.items():
        tr = audit["timestamp_range"]
        lines.append(f"| {name} | {audit['rows']} | {audit['columns_count']} | {audit['duplicate_rows']} | {audit['duplicate_timestamps']} | {audit['conflicting_duplicate_timestamp_groups']} | {tr['start']} to {tr['end']} | {audit['sampling_interval_minutes']['median']} | {audit['sampling_interval_minutes']['gaps_over_24h']} |")
    for name, audit in file_audits.items():
        lines.extend(["", f"### {name}", "",
                      "Columns: `" + "`, `".join(audit["columns"]) + "`", "",
                      "Data types: `" + json.dumps(audit["dtypes"], sort_keys=True) + "`", "",
                      "Missing counts: `" + json.dumps(audit["missing_values"], sort_keys=True) + "`", "",
                      f"Duplicate rows: {audit['duplicate_rows']}; duplicate timestamps: {audit['duplicate_timestamps']}; conflicting duplicate-time groups: {audit['conflicting_duplicate_timestamp_groups']}.", "",
                      "Sampling interval distribution (top 20 minutes): `" + json.dumps(audit["sampling_interval_minutes"]["counts_top_20"], sort_keys=True) + "`", "",
                      "Numeric min/max/mean/std:", "",
                      "| Field | Min | Max | Mean | Std |", "|---|---:|---:|---:|---:|"])
        for column, stats in audit["numeric_summary"].items():
            lines.append(f"| {column} | {stats['min']:.6g} | {stats['max']:.6g} | {stats['mean']:.6g} | {stats['std']:.6g} |")
        lines.extend(["", "Low-cardinality values and counts: `" + json.dumps(audit["unique_values_for_low_cardinality_fields"], sort_keys=True) + "`", "",
                      "Warnings: " + "; ".join(audit["warnings"])])
    lines.extend(["", "Original files are unchanged.", "",
                  "## Cross-file alignment", "",
                  f"Unique exact timestamps shared by all five files: **{overlap['all_five_exact_shared_timestamps']}**.",
                  f"After collapsing repeated minute records with numeric means and max for binary indicators: electrical timestamp union **{len(electrical_timestamps)}**, thermal/condition timestamps **{len(thermal_timestamps)}**, paired timestamps **{len(paired)}**, all-five exact timestamps **{len(exact_all)}**.",
                  "The exact paired counts are timestamp availability counts, not model-ready sample counts. Conflicting duplicate-minute records require the declared aggregation policy and quality flag before training.", "",
                  "## Target candidate and limits", "",
                  f"A conservative target candidate is `recorded_oti_alarm_or_trip_at_timestamp`, formed from source-documented `OTI_A` OR `OTI_T`. On the all-five exact timestamp population: {target_counts}.",
                  "The negative class means no recorded OTI alarm/trip, not verified normal operation. `OTI_A`, `OTI_T`, `OTI`, and `MOG_A` must be excluded from predictors for this target pending further semantic checks; `OTI` is excluded as a likely direct threshold proxy. This remains retrospective state classification, not future-risk prediction.",
                  "Alarm positives are concentrated in the earlier recording period; see `positive_by_month` in the JSON report. A chronological split may leave later test periods without positive cases, so supervised evaluation feasibility must be established before model training.", "",
                  "## Units and cadence", "",
                  "The source card says updates were every 15 minutes, and the observed median interval is 15 minutes. Actual files contain one-minute intervals, duplicate minute timestamps, and gaps longer than 24 hours. This contradicts a simple regular 15-minute assumption. No units are declared for measurements, so they remain unknown. OTI/WTI/ATI/OLI are treated as indicators, not Celsius temperatures.", "",
                  "![Observed interval frequencies](figures/sampling_interval_frequencies.png)", ""])
    (report_root / "phase2_data_audit.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_primary_audit(downloaded_at_utc="2026-12-27T13:39:09.5847153Z")
    print(json.dumps({"status": result["status"],
                      "paired": result["modality_availability_after_minute_aggregation"],
                      "target": result["verified_source_alarm_target_candidate"]}, indent=2, default=str))
