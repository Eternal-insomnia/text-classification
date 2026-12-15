import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy.sparse import csr_matrix, save_npz


@pytest.fixture
def temp_project_dir():
    """Создаёт временную директорию с фейковыми данными и params.yaml"""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Создаём структуру директорий
        processed_dir = tmpdir / "data" / "processed"
        output_dir = tmpdir / "outputs" / "report"
        processed_dir.mkdir(parents=True)
        output_dir.mkdir(parents=True)

        # Фейковые данные train/eval
        X_dense = np.random.rand(10, 5)
        X_sparse = csr_matrix(X_dense)
        save_npz(processed_dir / "X_train.npz", X_sparse)
        save_npz(processed_dir / "X_test.npz", X_sparse)

        pd.DataFrame({"label": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]}).to_parquet(
            processed_dir / "train.parquet"
        )
        pd.DataFrame({"label": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]}).to_parquet(
            processed_dir / "test.parquet"
        )

        # Фейковый params.yaml
        params = {
            "processed_dir": str(processed_dir),
            "output_dir": str(output_dir),
            "model": {"name": "logreg", "c": 1.0, "solver": "lbfgs", "max_iter": 100},
            "random_state": 42,
            "evaluation": {
                "accuracy_threshold": 0.5
            },  # Низкий порог для тестов, чтобы срабатывала регистрация
        }
        with open(tmpdir / "params.yaml", "w", encoding="utf-8") as f:
            yaml.dump(params, f)

        # Меняем рабочую директорию на временную для корректного чтения params.yaml
        original_cwd = os.getcwd()
        os.chdir(tmpdir)

        yield tmpdir

        os.chdir(original_cwd)
