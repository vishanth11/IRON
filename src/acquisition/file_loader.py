"""Safe, format-aware loading for recorded dataset files."""
from __future__ import annotations

from pathlib import Path
import pandas as pd


SUPPORTED_SUFFIXES = {".csv", ".parquet", ".pq"}


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load CSV or Parquet without modifying the source file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset file does not exist: {file_path}")
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported dataset extension '{suffix}'. Use CSV or Parquet.")
    if suffix == ".csv":
        return pd.read_csv(file_path)
    try:
        return pd.read_parquet(file_path)
    except ImportError as exc:
        raise RuntimeError("Parquet support requires an engine such as pyarrow.") from exc
