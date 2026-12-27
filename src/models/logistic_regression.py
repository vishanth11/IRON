"""Logistic-regression builder."""
from src.models.baseline_models import build_estimator


def create_logistic_regression(random_seed: int = 42):
    return build_estimator("logistic_regression", random_seed=random_seed)
