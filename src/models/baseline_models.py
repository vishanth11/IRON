"""Fixed, CPU-friendly estimator configurations used across all modalities."""
from __future__ import annotations

from typing import Any
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "dummy_most_frequent": {"family": "dummy", "scale": False},
    "logistic_regression": {"family": "linear", "scale": True, "C": 1.0, "max_iter": 2000,
                            "class_weight": "balanced"},
    "random_forest": {"family": "tree", "scale": False, "n_estimators": 300,
                      "max_depth": 8, "min_samples_leaf": 5, "class_weight": "balanced_subsample"},
    "hist_gradient_boosting": {"family": "boosting", "scale": False, "max_iter": 100,
                               "learning_rate": 0.08, "max_leaf_nodes": 15, "l2_regularization": 1.0},
    "linear_svm": {"family": "svm", "scale": True, "kernel": "linear", "class_weight": "balanced"},
}


def build_estimator(name: str, *, random_seed: int = 42):
    if name not in MODEL_CONFIGS:
        raise ValueError(f"Unsupported model family: {name}")
    cfg = MODEL_CONFIGS[name]
    if name == "dummy_most_frequent":
        return DummyClassifier(strategy="most_frequent")
    if name == "logistic_regression":
        return Pipeline([("scaler", StandardScaler()),
                         ("model", LogisticRegression(C=cfg["C"], max_iter=cfg["max_iter"],
                                                       class_weight=cfg["class_weight"], random_state=random_seed))])
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
                                      min_samples_leaf=cfg["min_samples_leaf"],
                                      class_weight=cfg["class_weight"], random_state=random_seed,
                                      n_jobs=-1)
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(max_iter=cfg["max_iter"], learning_rate=cfg["learning_rate"],
                                              max_leaf_nodes=cfg["max_leaf_nodes"],
                                              l2_regularization=cfg["l2_regularization"],
                                              random_state=random_seed)
    if name == "linear_svm":
        return Pipeline([("scaler", StandardScaler()),
                         ("model", SVC(kernel=cfg["kernel"], class_weight=cfg["class_weight"],
                                        random_state=random_seed))])
    raise AssertionError("unreachable")


def requires_class_sample_weight(name: str) -> bool:
    return name == "hist_gradient_boosting"
