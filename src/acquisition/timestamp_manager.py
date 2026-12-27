"""Timestamp parsing and sampling diagnostics without implicit resampling."""
from __future__ import annotations

from typing import Any
import pandas as pd


def parse_timestamps(frame: pd.DataFrame, column: str, *, utc: bool = True) -> pd.DataFrame:
    if column not in frame.columns:
        raise ValueError(f"Timestamp column '{column}' is not present.")
    result = frame.copy()
    result[column] = pd.to_datetime(result[column], errors="coerce", utc=utc)
    return result


def timestamp_diagnostics(frame: pd.DataFrame, column: str) -> dict[str, Any]:
    parsed = pd.to_datetime(frame[column], errors="coerce", utc=True).dropna().sort_values()
    intervals = parsed.diff().dt.total_seconds().dropna()
    return {
        "rows": int(len(frame)),
        "valid_timestamps": int(parsed.size),
        "invalid_timestamps": int(frame[column].notna().sum() - parsed.size),
        "duplicate_timestamps": int(parsed.duplicated().sum()),
        "start": None if parsed.empty else parsed.iloc[0].isoformat(),
        "end": None if parsed.empty else parsed.iloc[-1].isoformat(),
        "interval_seconds": {
            "count": int(intervals.size),
            "min": None if intervals.empty else float(intervals.min()),
            "median": None if intervals.empty else float(intervals.median()),
            "max": None if intervals.empty else float(intervals.max()),
            "unique_count": int(intervals.nunique()),
        },
    }


def timestamp_overlap(left: pd.Series, right: pd.Series) -> dict[str, Any]:
    a = pd.to_datetime(left, errors="coerce", utc=True).dropna()
    b = pd.to_datetime(right, errors="coerce", utc=True).dropna()
    if a.empty or b.empty:
        return {"overlap_start": None, "overlap_end": None, "exact_shared_count": 0}
    common = set(a) & set(b)
    start, end = max(a.min(), b.min()), min(a.max(), b.max())
    return {"overlap_start": start.isoformat() if start <= end else None,
            "overlap_end": end.isoformat() if start <= end else None,
            "exact_shared_count": len(common)}
