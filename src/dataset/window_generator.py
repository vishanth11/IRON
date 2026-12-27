"""Past-only fixed-row windows for telemetry sampled at verified intervals."""
from __future__ import annotations

import hashlib
import pandas as pd


def generate_windows(frame: pd.DataFrame, *, timestamp_column: str, feature_columns: list[str],
                     target_column: str | None, lookback: int, stride: int = 1,
                     minimum_valid_fraction: float = 1.0) -> pd.DataFrame:
    """Create windows ending at each sample; label is the current row, never a future target."""
    missing = [c for c in [timestamp_column, *feature_columns] if c not in frame]
    if target_column and target_column not in frame:
        missing.append(target_column)
    if missing:
        raise ValueError(f"Window input columns missing: {missing}")
    if lookback < 1 or stride < 1 or not 0 < minimum_valid_fraction <= 1:
        raise ValueError("Invalid window configuration")
    ordered = frame.sort_values(timestamp_column).reset_index(drop=True)
    rows = []
    for end in range(lookback - 1, len(ordered), stride):
        start = end - lookback + 1
        window = ordered.iloc[start:end + 1]
        values = window[feature_columns]
        valid_fraction = float(values.notna().all(axis=1).mean()) if feature_columns else 1.0
        if valid_fraction < minimum_valid_fraction:
            continue
        end_time = str(ordered.iloc[end][timestamp_column])
        sample_id = hashlib.sha256(f"{start}|{end}|{end_time}".encode("utf-8")).hexdigest()[:16]
        row = {"sample_id": sample_id, "start_timestamp": ordered.iloc[start][timestamp_column],
               "end_timestamp": ordered.iloc[end][timestamp_column], "valid_fraction": valid_fraction,
               "features": values.to_numpy().tolist()}
        row["target"] = ordered.iloc[end][target_column] if target_column else pd.NA
        rows.append(row)
    return pd.DataFrame(rows, columns=["sample_id", "start_timestamp", "end_timestamp", "valid_fraction", "features", "target"])
