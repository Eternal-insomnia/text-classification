"""Tests for evaluation module."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix, save_npz
from sklearn.dummy import DummyClassifier


class TestEvaluateModel:
    """Tests for the evaluation pipeline."""

    @pytest.fixture()
    def evaluation_data(self, tmp_path: Path) -> tuple[Path, Path, Path]:
        """Create minimal test data directory, model directory, and params.yaml."""
        datadir = tmp_path / "data"
        modeldir = tmp_path / "models"
        datadir.mkdir()
        modeldir.mkdir()

        # Sparse test matrix
        X_test = csr_matrix(np.random.randn(20, 10))
        npz_path = datadir / "X_test.npz"
        save_npz(npz_path, X_test)

        # Labels parquet
        labels = pd.DataFrame({"label": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1] * 2})
        labels.to_parquet(datadir / "test.parquet")

        # Train a simple model and save it
        model = DummyClassifier(strategy="prior", random_state=42)
        model.fit(X_test.toarray()[:10], labels["label"].values[:10])

        import joblib

        joblib.dump(model, modeldir / "logreg.joblib")

        # Write params.yaml in tmp_path so evaluation can find it
        params_content = "model:\n  name: logreg\n"
        (tmp_path / "params.yaml").write_text(params_content, encoding="utf-8")

        return datadir, modeldir, tmp_path

    def test_evaluation_creates_report_and_confusion_matrix(
        self, evaluation_data: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test that evaluation produces report CSV and confusion matrix PNG."""
        datadir, modeldir, workdir = evaluation_data
        outdir = workdir / "out"
        outdir.mkdir()

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "evaluation.py",
                "--datadir",
                str(datadir),
                "--modeldir",
                str(modeldir),
                "--out",
                str(outdir),
            ],
        )
        monkeypatch.chdir(workdir)

        from text_classification.model_training.evaluation import main

        main()

        report_path = outdir / "logreg_report.csv"
        cm_path = outdir / "logreg_confusion_matrix.png"

        assert report_path.exists(), "Classification report CSV not created"
        assert cm_path.exists(), "Confusion matrix PNG not created"

        # Verify report has expected columns
        report_df = pd.read_csv(report_path, index_col=0)
        assert "precision" in report_df.columns
        assert "recall" in report_df.columns
        assert "f1-score" in report_df.columns

    def test_evaluation_metrics_are_reasonable(
        self, evaluation_data: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test that evaluation metrics are valid floating point values."""
        datadir, modeldir, workdir = evaluation_data
        outdir = workdir / "out"
        outdir.mkdir()

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "evaluation.py",
                "--datadir",
                str(datadir),
                "--modeldir",
                str(modeldir),
                "--out",
                str(outdir),
            ],
        )
        monkeypatch.chdir(workdir)

        # Capture logger output to verify metrics
        import io
        import logging

        log_capture = io.StringIO()
        handler = logging.StreamHandler(log_capture)
        handler.setLevel(logging.INFO)

        from text_classification.model_training import evaluation as eval_module

        eval_module.logger.setLevel(logging.INFO)
        eval_module.logger.addHandler(handler)
        eval_module.logger.propagate = False

        try:
            eval_module.main()
        finally:
            eval_module.logger.removeHandler(handler)
            eval_module.logger.propagate = True

        log_output = log_capture.getvalue()
        assert "accuracy" in log_output
        assert "precision_macro" in log_output
        assert "f1_macro" in log_output

    @pytest.fixture()
    def single_class_model_data(self, tmp_path: Path) -> tuple[Path, Path, Path]:
        """Create data where model is trained on one class only."""
        datadir = tmp_path / "data"
        modeldir = tmp_path / "models"
        datadir.mkdir()
        modeldir.mkdir()

        # Training data: only class 0
        X_train = csr_matrix(np.random.randn(10, 10))
        y_train = np.array([0] * 10)

        # Test data: both classes 0 and 1
        X_test = csr_matrix(np.random.randn(20, 10))
        save_npz(datadir / "X_test.npz", X_test)

        labels = pd.DataFrame({"label": [0] * 10 + [1] * 10})
        labels.to_parquet(datadir / "test.parquet")

        # Train model to always predict class 0
        model = DummyClassifier(strategy="constant", constant=0)
        model.fit(X_train.toarray(), y_train)

        import joblib

        joblib.dump(model, modeldir / "logreg.joblib")

        params_content = "model:\n  name: logreg\n"
        (tmp_path / "params.yaml").write_text(params_content, encoding="utf-8")

        return datadir, modeldir, tmp_path

    def test_evaluation_with_unseen_classes(
        self, single_class_model_data: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test that evaluation handles zero_division gracefully when model never saw a class."""
        datadir, modeldir, workdir = single_class_model_data
        outdir = workdir / "out"
        outdir.mkdir()

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "evaluation.py",
                "--datadir",
                str(datadir),
                "--modeldir",
                str(modeldir),
                "--out",
                str(outdir),
            ],
        )
        monkeypatch.chdir(workdir)

        from text_classification.model_training.evaluation import main

        # Model trained only on class 0, but test data has both 0 and 1.
        # Model will predict only class 0, so class 1 gets zero_division.
        # zero_division=0 in evaluation.py must handle this without raising.
        main()

        report_path = outdir / "logreg_report.csv"
        assert report_path.exists()
