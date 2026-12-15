"""Tests for training module."""

from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from text_classification.model_training.train import train_model


@pytest.fixture()
def synthetic_data() -> tuple[csr_matrix, np.ndarray]:
    """Create synthetic classification data."""
    X_train, y_train = make_classification(
        n_samples=100,
        n_features=30,
        n_informative=10,
        n_redundant=3,
        n_classes=3,
        random_state=42,
    )
    return csr_matrix(X_train), y_train


@pytest.fixture()
def simple_logreg() -> LogisticRegression:
    model = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", random_state=42)
    return model


# TODO: исправить тест, чтобы тот не сохранял свои результаты в mlflow
class TestTrainModel:
    """Tests for the train_model dispatcher."""

    def test_save_logreg_weight_persistence(
        self, synthetic_data: tuple, tmp_path: Path, simple_logreg: LogisticRegression
    ) -> None:
        """Test saving of trained weights"""
        X_train, y_train = synthetic_data
        train_model(model=simple_logreg, X=X_train, y=y_train, out_dir=tmp_path)
        model_path = tmp_path / "logreg.joblib"

        assert model_path.exists()
