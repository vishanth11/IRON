"""Dataset inspection and non-destructive validation summaries."""
from __future__ import annotations

from typing import Any
import pandas as pd


def inspect_dataset(
    frame: pd.DataFrame,
    timestamp_column: str = "timestamp",
    source_name: str | None = None,
) -> dict[str, Any]:
    """Return inspection findings; never silently remove or alter records."""
    findings: list[dict[str, str]] = []
    if frame.empty:
        findings.append({"severity": "error", "message": "Dataset contains no records."})
    if frame.columns.duplicated().any():
        findings.append({"severity": "error", "message": "Duplicate column names are present."})

    missing = {str(k): int(v) for k, v in frame.isna().sum().items() if int(v) > 0}
    if missing:
        findings.append({"severity": "warning", "message": "Missing values are present."})

    duplicate_rows = int(frame.duplicated().sum())
    if duplicate_rows:
        findings.append({"severity": "warning", "message": "Duplicate full rows are present."})

    timestamp_summary: dict[str, Any] = {"column": timestamp_column, "present": timestamp_column in frame.columns}
    if timestamp_column in frame.columns:
        parsed = pd.to_datetime(frame[timestamp_column], errors="coerce", utc=True)
        invalid = int(parsed.isna().sum())
        duplicate_ts = int(parsed.dropna().duplicated().sum())
        ordered = parsed.dropna().sort_values()
        deltas = ordered.diff().dropna().dt.total_seconds()
        timestamp_summary.update({
            "invalid_count": invalid,
            "duplicate_count": duplicate_ts,
            "start": None if ordered.empty else ordered.iloc[0].isoformat(),
            "end": None if ordered.empty else ordered.iloc[-1].isoformat(),
            "median_interval_seconds": None if deltas.empty else float(deltas.median()),
            "estimated_frequency_hz": None if deltas.empty or deltas.median() <= 0 else float(1 / deltas.median()),
        })
        if invalid:
            findings.append({"severity": "warning", "message": f"{invalid} timestamp values could not be parsed."})
        if duplicate_ts:
            findings.append({"severity": "warning", "message": f"{duplicate_ts} duplicate timestamps are present."})

    numeric = frame.select_dtypes(include="number")
    constant_columns = [str(c) for c in numeric.columns if numeric[c].nunique(dropna=True) <= 1]
    if constant_columns:
        findings.append({"severity": "warning", "message": "Constant or empty numeric channels detected."})

    return {
        "source_name": source_name,
        "status": "invalid" if any(x["severity"] == "error" for x in findings) else "valid",
        "record_count": int(len(frame)),
        "column_count": int(len(frame.columns)),
        "columns": [{"name": str(c), "dtype": str(frame[c].dtype)} for c in frame.columns],
        "missing_values": missing,
        "duplicate_full_rows": duplicate_rows,
        "constant_numeric_columns": constant_columns,
        "timestamp": timestamp_summary,
        "findings": findings,
    }
