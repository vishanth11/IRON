"""Descriptive temporal covariate-shift calculations (PSI, KS, Jensen-Shannon)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp


def _binned_distributions(a: np.ndarray, b: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray] | None:
    edges = np.unique(np.quantile(a, np.linspace(0.0, 1.0, bins + 1)))
    if len(edges) < 2:
        return None
    edges[0], edges[-1] = -np.inf, np.inf
    pa = np.histogram(a, bins=edges)[0] / len(a)
    pb = np.histogram(b, bins=edges)[0] / len(b)
    pa = np.clip(pa, 1e-6, None)
    pb = np.clip(pb, 1e-6, None)
    pa /= pa.sum()
    pb /= pb.sum()
    return pa, pb


def compare_segments(reference: pd.DataFrame, current: pd.DataFrame, *, bins: int = 10) -> pd.DataFrame:
    """Compare feature distributions between chronological segments; shift != fault proof."""
    if reference.empty or current.empty:
        raise ValueError("Both segments must be nonempty")
    rows = []
    for col in reference.columns.intersection(current.columns):
        ref_na_rate = float(reference[col].isna().mean())
        cur_na_rate = float(current[col].isna().mean())
        a = reference[col].dropna().to_numpy(dtype=float)
        b = current[col].dropna().to_numpy(dtype=float)
        if not len(a) or not len(b):
            continue
        dists = _binned_distributions(a, b, bins=bins)
        if dists is None:
            psi = 0.0
            jsd = 0.0
        else:
            pa, pb = dists
            psi = float(np.sum((pb - pa) * np.log(pb / pa)))
            jsd = float(jensenshannon(pa, pb, base=2) ** 2)
        ks = ks_2samp(a, b, method="auto")
        rows.append(
            {
                "feature": col,
                "reference_n": int(len(a)),
                "current_n": int(len(b)),
                "reference_mean": float(np.mean(a)),
                "current_mean": float(np.mean(b)),
                "reference_std": float(np.std(a, ddof=0)),
                "current_std": float(np.std(b, ddof=0)),
                "missing_rate_delta": float(cur_na_rate - ref_na_rate),
                "ks_statistic": float(ks.statistic),
                "ks_p_value": float(ks.pvalue),
                "psi": psi,
                "js_divergence_bits": jsd,
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=[
                "feature", "reference_n", "current_n", "reference_mean", "current_mean",
                "reference_std", "current_std", "missing_rate_delta", "ks_statistic",
                "ks_p_value", "psi", "js_divergence_bits",
            ]
        )
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def rolling_segment_shift(
    frame: pd.DataFrame,
    feature_columns: list[str],
    timestamp_column: str,
    *,
    n_segments: int = 4,
    bins: int = 10,
) -> pd.DataFrame:
    """Split a chronological DataFrame into equal segments and compare against segment 0."""
    if frame.empty or n_segments < 2:
        raise ValueError("Nonempty DataFrame and n_segments >= 2 required")
    if timestamp_column not in frame.columns:
        raise ValueError(f"Timestamp column '{timestamp_column}' missing")
    ordered = frame.sort_values(timestamp_column).reset_index(drop=True)
    chunks = np.array_split(np.arange(len(ordered)), n_segments)
    ref = ordered.iloc[chunks[0]][feature_columns]
    summaries = []
    for idx in range(1, n_segments):
        cur_slice = ordered.iloc[chunks[idx]]
        seg_df = compare_segments(ref, cur_slice[feature_columns], bins=bins)
        summaries.append(
            {
                "segment_index": int(idx),
                "segment_rows": int(len(cur_slice)),
                "start_timestamp": str(cur_slice[timestamp_column].iloc[0]),
                "end_timestamp": str(cur_slice[timestamp_column].iloc[-1]),
                "mean_psi": float(seg_df["psi"].mean()),
                "max_psi": float(seg_df["psi"].max()),
                "top_shifted_feature": str(seg_df.iloc[0]["feature"]),
                "mean_js_divergence_bits": float(seg_df["js_divergence_bits"].mean()),
            }
        )
    return pd.DataFrame(summaries)
