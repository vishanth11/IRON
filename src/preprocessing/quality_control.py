"""Non-destructive data-quality flags."""
from __future__ import annotations

import numpy as np
import pandas as pd


def quality_flags(frame: pd.DataFrame, numeric_columns: list[str] | None = None) -> pd.DataFrame:
    result = frame.copy()
    cols = numeric_columns or list(frame.select_dtypes(include="number").columns)
    result["missing_data_flag"] = frame[cols].isna().any(axis=1) if cols else False
    result["nonfinite_data_flag"] = ~np.isfinite(frame[cols].apply(pd.to_numeric, errors="coerce")).all(axis=1) if cols else False
    return result
