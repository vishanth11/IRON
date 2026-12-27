"""Consistent sample identities for modality comparisons."""
from __future__ import annotations

import hashlib
import pandas as pd


def build_window_table(frame: pd.DataFrame, *, timestamp_column: str, target_column: str | None,
                       sample_id_column: str | None = None) -> pd.DataFrame:
    if timestamp_column not in frame:
        raise ValueError(f"Timestamp column '{timestamp_column}' is required")
    if target_column and target_column not in frame:
        raise ValueError(f"Target column '{target_column}' is missing")
    out = frame.copy().sort_values(timestamp_column).reset_index(drop=True)
    if sample_id_column:
        if sample_id_column not in out:
            raise ValueError(f"Sample ID column '{sample_id_column}' is missing")
        out["sample_id"] = out[sample_id_column].astype(str)
    else:
        out["sample_id"] = out[timestamp_column].astype(str).map(
            lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest()[:16])
    out["target"] = out[target_column] if target_column else pd.NA
    return out


def paired_sample_ids(frame: pd.DataFrame, electrical_columns: list[str], thermal_columns: list[str]) -> list[str]:
    required = electrical_columns + thermal_columns
    missing = [c for c in required if c not in frame]
    if missing:
        raise ValueError(f"Paired comparison columns missing: {missing}")
    return frame.loc[frame[required].notna().all(axis=1), "sample_id"].astype(str).tolist()
