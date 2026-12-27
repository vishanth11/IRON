"""Conservative timestamp integration for independently sampled recordings."""
from __future__ import annotations

from typing import Any
import pandas as pd

from src.acquisition.timestamp_manager import parse_timestamps, timestamp_diagnostics, timestamp_overlap


def audit_bundle(frames: dict[str, pd.DataFrame], timestamp_column: str) -> dict[str, Any]:
    audits: dict[str, Any] = {}
    for name, frame in frames.items():
        numeric = frame.select_dtypes(include="number")
        categorical = frame.select_dtypes(exclude="number")
        audits[name] = {
            "rows": int(len(frame)), "columns": list(map(str, frame.columns)),
            "dtypes": {str(c): str(t) for c, t in frame.dtypes.items()},
            "missing": {str(c): int(n) for c, n in frame.isna().sum().items() if n},
            "duplicate_rows": int(frame.duplicated().sum()),
            "numeric_summary": {} if numeric.empty else numeric.describe().to_dict(),
            "categorical_unique_values": {str(c): [str(v) for v in categorical[c].dropna().unique()[:100]]
                                          for c in categorical.columns},
            "timestamp": timestamp_diagnostics(frame, timestamp_column) if timestamp_column in frame else None,
        }
    overlaps: dict[str, Any] = {}
    names = list(frames)
    for i, left_name in enumerate(names):
        for right_name in names[i + 1:]:
            left, right = frames[left_name], frames[right_name]
            if timestamp_column in left and timestamp_column in right:
                overlaps[f"{left_name}__{right_name}"] = timestamp_overlap(left[timestamp_column], right[timestamp_column])
    return {"files": audits, "pairwise_timestamp_overlap": overlaps}


def integrate_exact(frames: dict[str, pd.DataFrame], timestamp_column: str) -> pd.DataFrame:
    """Full outer exact-time integration; duplicate keys fail explicitly."""
    if not frames:
        raise ValueError("No dataset files were provided.")
    merged: pd.DataFrame | None = None
    for source_name, original in frames.items():
        if timestamp_column not in original:
            raise ValueError(f"{source_name} has no timestamp column '{timestamp_column}'.")
        frame = parse_timestamps(original, timestamp_column).sort_values(timestamp_column)
        if frame[timestamp_column].isna().any():
            raise ValueError(f"{source_name} contains invalid timestamps; resolve them before integration.")
        if frame[timestamp_column].duplicated().any():
            raise ValueError(f"{source_name} contains duplicate timestamps; aggregation policy is required.")
        frame = frame.rename(columns={c: f"{source_name}:{c}" for c in frame.columns if c != timestamp_column})
        if merged is None:
            merged = frame
        else:
            merged = merged.merge(frame, on=timestamp_column, how="outer", validate="one_to_one")
    assert merged is not None
    value_cols = [c for c in merged.columns if c != timestamp_column]
    merged["missing_data_flag"] = merged[value_cols].isna().any(axis=1)
    return merged.sort_values(timestamp_column).reset_index(drop=True)


def integrate_asof(frames: dict[str, pd.DataFrame], timestamp_column: str,
                   tolerance: str, *, direction: str = "backward") -> pd.DataFrame:
    """As-of integration against first frame; backward is default to prevent future leakage."""
    if not frames:
        raise ValueError("No dataset files were provided.")
    iterator = iter(frames.items())
    anchor_name, anchor_raw = next(iterator)
    anchor = parse_timestamps(anchor_raw, timestamp_column).sort_values(timestamp_column)
    if anchor[timestamp_column].isna().any():
        raise ValueError(f"{anchor_name} contains invalid timestamps.")
    if anchor[timestamp_column].duplicated().any():
        raise ValueError(f"{anchor_name} contains duplicate timestamps.")
    if direction not in {"backward", "forward", "nearest"}:
        raise ValueError("direction must be backward, forward, or nearest")
    result = anchor.rename(columns={timestamp_column: "aligned_timestamp"}).copy()
    tol = pd.Timedelta(tolerance)
    for source_name, raw in iterator:
        frame = parse_timestamps(raw, timestamp_column).sort_values(timestamp_column)
        if frame[timestamp_column].isna().any():
            raise ValueError(f"{source_name} contains invalid timestamps.")
        if frame[timestamp_column].duplicated().any():
            raise ValueError(f"{source_name} contains duplicate timestamps.")
        frame = frame.rename(columns={timestamp_column: f"{source_name}:original_timestamp"})
        frame = frame.rename(columns={c: f"{source_name}:{c}" for c in frame.columns if c.endswith(":original_timestamp") is False})
        right_time = f"{source_name}:original_timestamp"
        result = pd.merge_asof(result.sort_values("aligned_timestamp"), frame.sort_values(right_time),
                               left_on="aligned_timestamp", right_on=right_time,
                               direction=direction, tolerance=tol)
        result[f"{source_name}:time_difference_seconds"] = (
            result[right_time] - result["aligned_timestamp"]).dt.total_seconds()
        result[f"{source_name}:stale"] = result[right_time].isna()
    return result
