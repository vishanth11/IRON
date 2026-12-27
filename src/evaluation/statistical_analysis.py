"""Temporal block-bootstrap diagnostics with explicit sparse-group guards."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


def block_bootstrap_binary_metrics(
    y_true,
    y_pred,
    block_ids,
    *,
    n_bootstrap: int = 500,
    seed: int = 42,
    min_positive_blocks: int = 5,
) -> dict[str, Any]:
    """Compute temporal block-bootstrap descriptive intervals across independent blocks (e.g. days).

    Never treats individual minute rows as independent observations. If fewer than
    `min_positive_blocks` blocks contain positive events, marks significance inference
    as unsupported and reports descriptive dispersion only.
    """
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    blocks = np.asarray(block_ids)
    if not (len(yt) == len(yp) == len(blocks)) or not len(yt):
        raise ValueError("Aligned nonempty arrays required")
    if n_bootstrap < 10:
        raise ValueError("n_bootstrap must be at least 10")

    df = pd.DataFrame({"y": yt, "pred": yp, "block": blocks})
    unique_blocks = df["block"].unique()
    pos_blocks = int(df.groupby("block")["y"].sum().gt(0).sum())
    grouped = {b: (g["y"].to_numpy(), g["pred"].to_numpy()) for b, g in df.groupby("block")}

    rng = np.random.default_rng(seed)
    accs, mf1s, bals = [], [], []
    for _ in range(n_bootstrap):
        sampled = rng.choice(unique_blocks, size=len(unique_blocks), replace=True)
        ys = np.concatenate([grouped[b][0] for b in sampled])
        ps = np.concatenate([grouped[b][1] for b in sampled])
        accs.append(float(accuracy_score(ys, ps)))
        mf1s.append(float(f1_score(ys, ps, average="macro", zero_division=0)))
        if len(np.unique(ys)) == 2:
            bals.append(float(balanced_accuracy_score(ys, ps)))

    sufficient = pos_blocks >= min_positive_blocks and len(unique_blocks) >= 5
    return {
        "n_rows": int(len(yt)),
        "n_blocks": int(len(unique_blocks)),
        "n_positive_blocks": pos_blocks,
        "min_positive_blocks_for_inference": int(min_positive_blocks),
        "inference_status": (
            "block_bootstrap_interval_computed"
            if sufficient
            else "descriptive_only_insufficient_positive_blocks"
        ),
        "statistical_significance_claimed": False,
        "macro_f1_point": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "macro_f1_ci95_descriptive": [float(np.percentile(mf1s, 2.5)), float(np.percentile(mf1s, 97.5))],
        "balanced_accuracy_point": float(balanced_accuracy_score(yt, yp)) if len(np.unique(yt)) == 2 else None,
        "balanced_accuracy_ci95_descriptive": (
            [float(np.percentile(bals, 2.5)), float(np.percentile(bals, 97.5))] if bals else None
        ),
        "accuracy_ci95_descriptive": [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))],
        "limitation": (
            None
            if sufficient
            else f"Only {pos_blocks} temporal blocks contain positive labels (< {min_positive_blocks}); intervals are descriptive only."
        ),
    }
