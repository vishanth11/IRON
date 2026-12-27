"""Electrical telemetry processing; no waveform claims for aggregate data."""
from __future__ import annotations

import logging
import pandas as pd

logger = logging.getLogger(__name__)


def process_electrical(frame: pd.DataFrame, columns: list[str], *, rolling_window: int = 3) -> pd.DataFrame:
    """Return numeric telemetry plus past-only rolling summaries and differences."""
    missing = [c for c in columns if c not in frame]
    if missing:
        raise ValueError(f"Electrical columns are missing: {missing}")
    if rolling_window < 1:
        raise ValueError("rolling_window must be positive")
    result = frame[columns].apply(pd.to_numeric, errors="coerce").copy()
    for col in columns:
        result[f"{col}__mean_{rolling_window}"] = result[col].rolling(rolling_window, min_periods=1).mean()
        result[f"{col}__std_{rolling_window}"] = result[col].rolling(rolling_window, min_periods=2).std()
        result[f"{col}__diff"] = result[col].diff()
    logger.info("Processed %d electrical telemetry columns", len(columns))
    return result
