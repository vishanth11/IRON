"""Permutation importance utilities, including class-specific sensitivity checks."""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import make_scorer, recall_score

logger = logging.getLogger(__name__)


def _validate_inputs(x: pd.DataFrame, y: pd.Series, repeats: int) -> None:
    if x.empty or len(x) != len(y) or x.isna().any().any():
        raise ValueError("Importance inputs must be nonempty, aligned, and complete")
    if repeats < 1:
        raise ValueError("repeats must be positive")


def compute_permutation_importance(
    model: Any,
    x: pd.DataFrame,
    y: pd.Series,
    *,
    scoring: str = "f1_macro",
    repeats: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Return validation-population permutation importance (mean, std, min, max)."""
    _validate_inputs(x, y, repeats)
    result = permutation_importance(
        model, x, y, scoring=scoring, n_repeats=repeats, random_state=seed, n_jobs=1
    )
    frame = pd.DataFrame(
        {
            "feature": list(x.columns),
            "importance_mean": result.importances_mean.astype(float),
            "importance_std": result.importances_std.astype(float),
            "importance_min": np.min(result.importances, axis=1).astype(float),
            "importance_max": np.max(result.importances, axis=1).astype(float),
            "scoring": scoring,
        }
    )
    logger.info("Computed permutation importance for %d features (scoring=%s)", len(x.columns), scoring)
    return frame.sort_values("importance_mean", ascending=False).reset_index(drop=True)


def class_specific_permutation_importance(
    model: Any,
    x: pd.DataFrame,
    y: pd.Series,
    *,
    repeats: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute per-class recall drop under feature permutation for binary labels."""
    _validate_inputs(x, y, repeats)
    classes = sorted(set(np.asarray(y, dtype=int).tolist()))
    frames: list[pd.DataFrame] = []
    for cls in classes:
        scorer = make_scorer(recall_score, pos_label=cls, zero_division=0)
        res = permutation_importance(
            model, x, y, scoring=scorer, n_repeats=repeats, random_state=seed, n_jobs=1
        )
        frames.append(
            pd.DataFrame(
                {
                    "target_class": int(cls),
                    "feature": list(x.columns),
                    "recall_loss_mean": res.importances_mean.astype(float),
                    "recall_loss_std": res.importances_std.astype(float),
                }
            )
        )
    if not frames:
        return pd.DataFrame(columns=["target_class", "feature", "recall_loss_mean", "recall_loss_std"])
    return pd.concat(frames, ignore_index=True).sort_values(
        ["target_class", "recall_loss_mean"], ascending=[True, False]
    ).reset_index(drop=True)
