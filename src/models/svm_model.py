"""Linear SVM builder."""
from src.models.baseline_models import build_estimator


def create_svm(random_seed: int = 42):
    return build_estimator("linear_svm", random_seed=random_seed)
