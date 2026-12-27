"""Prepare a traceable, minute-level paired population from the five real CSVs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.acquisition.audit_report import TIMESTAMP
from src.acquisition.dataset_adapter import EXPECTED_FILES
from src.dataset.leakage_audit import audit_feature_label_dependencies


TARGET_COLUMN = "recorded_oti_alarm_or_trip"
TARGET_FIELDS = ["OTI_A", "OTI_T"]
EXCLUDED_THERMAL_PROXY_FIELDS = ["OTI", "MOG_A"]
BINARY_INDICATORS = {"WTI", "OTI_A", "OTI_T", "MOG_A"}


def _collapse_source(frame: pd.DataFrame, source_name: str) -> pd.DataFrame:
    if TIMESTAMP not in frame:
        raise ValueError(f"{source_name}: timestamp field {TIMESTAMP} missing")
    local = frame.copy()
    local[TIMESTAMP] = pd.to_datetime(local[TIMESTAMP], errors="coerce")
    if local[TIMESTAMP].isna().any():
        raise ValueError(f"{source_name}: invalid timestamps require manual review")
    numeric = list(local.select_dtypes(include="number").columns)
    policies = {col: ("max" if col in BINARY_INDICATORS else "mean") for col in numeric}
    grouped = local.groupby(TIMESTAMP, sort=True)
    out = grouped.agg(policies)
    sizes = grouped.size()
    distinct_sizes = local.drop_duplicates().groupby(TIMESTAMP, sort=True).size()
    conflicts = distinct_sizes.reindex(sizes.index, fill_value=0).gt(1).astype("int8")
    out[f"{source_name}__raw_rows_at_timestamp"] = sizes
    out[f"{source_name}__duplicate_timestamp_flag"] = sizes.gt(1)
    out[f"{source_name}__conflicting_duplicate_timestamp_flag"] = conflicts.astype(bool)
    out = out.reset_index()
    out = out.rename(columns={col: f"{source_name}:{col}" for col in numeric})
    return out


def _sample_id(timestamp: pd.Timestamp) -> str:
    return hashlib.sha256(timestamp.isoformat().encode("utf-8")).hexdigest()[:20]


def prepare_primary_dataset(data_dir: str | Path = "data/raw/distributed_transformer_monitoring",
                            output_dir: str | Path = "data/processed",
                            reports_dir: str | Path = "reports") -> dict[str, Any]:
    root, out_dir, report_dir = Path(data_dir), Path(output_dir), Path(reports_dir)
    missing = [name for name in EXPECTED_FILES if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Primary dataset files missing: {missing}")
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    mapping = yaml.safe_load(Path("configs/dataset_mapping.yaml").read_text(encoding="utf-8"))
    tables: dict[str, pd.DataFrame] = {}
    for filename in EXPECTED_FILES:
        raw = pd.read_csv(root / filename)
        short = Path(filename).stem
        tables[filename] = _collapse_source(raw, short)
    merged = tables[EXPECTED_FILES[0]]
    for filename in EXPECTED_FILES[1:]:
        merged = merged.merge(tables[filename], on=TIMESTAMP, how="outer", validate="one_to_one")
    merged = merged.sort_values(TIMESTAMP).reset_index(drop=True)
    source_names = [Path(name).stem for name in EXPECTED_FILES]
    for source in source_names:
        merged[f"{source}__source_present"] = merged[f"{source}__raw_rows_at_timestamp"].notna()
    merged["missing_source_flag"] = ~merged[[f"{source}__source_present" for source in source_names]].all(axis=1)
    conflict_cols = [f"{source}__conflicting_duplicate_timestamp_flag" for source in source_names]
    merged["conflicting_duplicate_timestamp_flag"] = merged[conflict_cols].fillna(False).any(axis=1)
    merged["quality_eligible"] = ~merged["conflicting_duplicate_timestamp_flag"]
    merged["sample_id"] = merged[TIMESTAMP].map(_sample_id)

    timestamp_sets = {name: set(table[TIMESTAMP]) for name, table in tables.items()}
    paired_times = set.intersection(*timestamp_sets.values())
    paired = merged.loc[merged[TIMESTAMP].isin(paired_times)].copy().sort_values(TIMESTAMP).reset_index(drop=True)
    paired["target_definition"] = "no_recorded_oti_alarm_or_trip"
    target = paired["Overview:OTI_A"].fillna(0).gt(0) | paired["Overview:OTI_T"].fillna(0).gt(0)
    paired[TARGET_COLUMN] = target.astype("int8")
    paired["target_definition"] = paired[TARGET_COLUMN].map({0: "no_recorded_oti_alarm_or_trip",
                                                              1: "recorded_oti_alarm_or_trip"})

    file_maps = mapping.get("files", {})
    electrical_features = []
    for filename in ["CurrentVoltage.csv", "Power.csv", "PowerFactor.csv", "TotalPower.csv"]:
        source = Path(filename).stem
        for original, canonical in file_maps.get(filename, {}).items():
            if original != TIMESTAMP:
                qualified = f"{source}:{original}"
                if qualified in paired:
                    electrical_features.append(qualified)
    thermal_features = ["Overview:WTI", "Overview:ATI", "Overview:OLI"]
    for col in thermal_features:
        if col not in paired:
            thermal_features.remove(col)
    all_features = electrical_features + thermal_features
    leakage = audit_feature_label_dependencies(paired, TARGET_COLUMN, all_features,
                                                declared_target_sources=[f"Overview:{name}" for name in TARGET_FIELDS])
    leakage["manually_excluded_source_columns"] = [f"Overview:{name}" for name in
        TARGET_FIELDS + EXCLUDED_THERMAL_PROXY_FIELDS]
    leakage["exclusion_reason"] = {
        "Overview:OTI_A": "direct target component",
        "Overview:OTI_T": "direct target component",
        "Overview:OTI": "excluded as a likely direct threshold proxy for the oil-temperature alarm/trip target; source units are unknown",
        "Overview:MOG_A": "excluded because source documentation identifies an indicator but does not verify its alarm semantics",
        TIMESTAMP: "metadata only; not an ML predictor",
    }

    # Chronological boundaries are fixed before training. The event-present test period
    # is explicit because a tail-period split would have zero positive labels.
    bounds = {
        "train": ("2019-06-25 00:00:00", "2019-07-15 23:59:59"),
        "validation": ("2019-07-16 00:00:00", "2019-08-15 23:59:59"),
        "test": ("2019-08-16 00:00:00", "2020-04-15 00:00:00"),
    }
    paired["split"] = "excluded_outside_declared_periods"
    for split, (start, end) in bounds.items():
        mask = paired[TIMESTAMP].between(pd.Timestamp(start), pd.Timestamp(end), inclusive="both")
        paired.loc[mask, "split"] = split
    split_summary = {}
    paired_eligible = paired.loc[paired["quality_eligible"]]
    for split, group in paired_eligible.groupby("split", sort=False):
        split_summary[split] = {"rows": int(len(group)), "positive": int(group[TARGET_COLUMN].sum()),
                                "negative": int((group[TARGET_COLUMN] == 0).sum()),
                                "start": None if group.empty else group[TIMESTAMP].min().isoformat(),
                                "end": None if group.empty else group[TIMESTAMP].max().isoformat()}

    # Persist one canonical paired table; modality experiments select columns from the
    # same rows and split labels, preserving sample IDs and target definitions.
    processed_path = out_dir / "distributed_transformer_paired.csv"
    paired.to_csv(processed_path, index=False)
    manifest = {
        "dataset_source": "Distributed Transformer Monitoring / Kaggle version 1",
        "target_column": TARGET_COLUMN,
        "target_definition": "OTI_A OR OTI_T > 0 on the same minute after max aggregation of repeated minute indicator states",
        "target_negative_label": "No recorded OTI alarm or trip; not verified normal operation",
        "aggregation": {"continuous_numeric": "mean per repeated minute", "binary_indicator": "max per repeated minute",
                        "quality_flags": "raw row count, repeated timestamp, conflicting duplicate timestamp"},
        "paired_population_rows_before_quality_filter": int(len(paired)),
        "paired_population_rows": int(len(paired_eligible)),
        "sample_ids": paired_eligible["sample_id"].tolist(),
        "included_sample_ids": paired_eligible["sample_id"].tolist(),
        "excluded_sample_ids": paired.loc[~paired["quality_eligible"], "sample_id"].tolist(),
        "quality_filter": "exclude rows where any source had conflicting records at the same minute; retain conflict flags in full canonical table",
        "electrical_features": electrical_features,
        "thermal_condition_features": thermal_features,
        "excluded_target_or_proxy_fields": leakage["manually_excluded_source_columns"],
        "split_boundaries": bounds,
        "split_summary": split_summary,
        "processed_file": str(processed_path),
        "status": "prepared_for_cautious_classical_baseline_only",
    }
    (report_dir / "data_leakage_audit.json").write_text(json.dumps(leakage, indent=2), encoding="utf-8")
    (report_dir / "temporal_validation_plan.md").write_text(
        "# Temporal validation plan — actual dataset\n\n"
        "The source has no transformer ID or session ID. It is treated as one monitoring source. "
        "Model evaluation uses a chronological split, not random rows. Because all-five paired positives are concentrated in July–September 2019, "
        "the declared training, validation, and test date periods are recorded in `reports/paired_population_manifest.json`. "
        "Validation has very few positives and therefore cannot support broad hyperparameter tuning; use fixed, modest classical baselines and report this limitation. "
        "No windows cross split boundaries; model inputs are contemporaneous row telemetry, not future observations.\n",
        encoding="utf-8")
    (report_dir / "paired_population_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    result = prepare_primary_dataset()
    print(json.dumps({"rows": result["paired_population_rows"], "splits": result["split_summary"],
                      "target": result["target_definition"]}, indent=2))
