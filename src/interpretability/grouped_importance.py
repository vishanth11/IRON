"""Grouped permutation importance and correlation cluster analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score


def grouped_permutation_importance(
    model,
    x: pd.DataFrame,
    y: pd.Series,
    groups: dict[str, list[str]],
    *,
    repeats: int = 10,
    seed: int = 42,
    metric: str = "macro_f1",
) -> pd.DataFrame:
    """Permute all columns in a group using the same row permutation and score loss."""
    if len(x) != len(y) or not len(x):
        raise ValueError("Aligned nonempty data required")
    if repeats < 1:
        raise ValueError("repeats must be positive")
    if metric not in {"macro_f1", "balanced_accuracy"}:
        raise ValueError("metric must be 'macro_f1' or 'balanced_accuracy'")

    scorer = (
        (lambda yt, yp: float(f1_score(yt, yp, average="macro", zero_division=0)))
        if metric == "macro_f1"
        else (lambda yt, yp: float(balanced_accuracy_score(yt, yp)))
    )

    rng = np.random.default_rng(seed)
    baseline = scorer(y, model.predict(x))
    rows = []
    for name, cols in groups.items():
        if not cols or set(cols) - set(x.columns):
            raise ValueError(f"Invalid columns for group {name}")
        losses = []
        for _ in range(repeats):
            order = rng.permutation(len(x))
            xp = x.copy()
            xp.loc[:, cols] = x.iloc[order][cols].to_numpy()
            losses.append(baseline - scorer(y, model.predict(xp)))
        rows.append(
            {
                "group": name,
                "n_features": len(cols),
                "baseline_score": baseline,
                "importance_mean": float(np.mean(losses)),
                "importance_std": float(np.std(losses, ddof=1)) if repeats > 1 else 0.0,
                "metric": metric,
                "method": "joint row permutation; avoids naive summation across correlated features",
            }
        )
    out = pd.DataFrame(rows).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    positive_sum = float(out["importance_mean"].clip(lower=0.0).sum())
    if positive_sum > 0:
        out["relative_positive_share"] = (out["importance_mean"].clip(lower=0.0) / positive_sum).astype(float)
    else:
        out["relative_positive_share"] = np.nan
    return out


def analyze_feature_correlations(
    x: pd.DataFrame,
    *,
    method: str = "spearman",
    threshold: float = 0.90,
) -> dict[str, object]:
    """Identify highly correlated pairs and connected collinearity clusters."""
    if x.empty:
        raise ValueError("Input DataFrame must be nonempty")
    if method not in {"pearson", "spearman", "kendall"}:
        raise ValueError("method must be pearson, spearman, or kendall")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")

    corr = x.corr(method=method)
    cols = list(corr.columns)
    adj: dict[str, set[str]] = {c: set() for c in cols}
    pairs: list[dict[str, object]] = []
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            val = corr.loc[a, b]
            if pd.isna(val):
                continue
            r = float(val)
            if abs(r) >= threshold:
                pairs.append({"feature_a": a, "feature_b": b, "correlation": r, "abs_correlation": abs(r)})
                adj[a].add(b)
                adj[b].add(a)

    visited: set[str] = set()
    clusters: list[list[str]] = []
    for col in cols:
        if col in visited:
            continue
        stack = [col]
        comp: list[str] = []
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            comp.append(node)
            stack.extend(adj[node] - visited)
        clusters.append(sorted(comp))

    pairs_df = (
        pd.DataFrame(pairs).sort_values("abs_correlation", ascending=False).reset_index(drop=True)
        if pairs
        else pd.DataFrame(columns=["feature_a", "feature_b", "correlation", "abs_correlation"])
    )
    return {
        "method": method,
        "threshold": float(threshold),
        "correlation_matrix": corr,
        "high_correlation_pairs": pairs_df,
        "clusters": clusters,
        "n_clusters": len(clusters),
        "n_multifeature_clusters": sum(1 for c in clusters if len(c) > 1),
    }
