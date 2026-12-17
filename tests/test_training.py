import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from text_classification.model_training.train import (
    build_model_params,
    create_model,
    get_experiment_name,
)


class TestBuildModelParams:
    """Tests for build_model_params — извлечение гиперпараметров из params dict."""

    def test_default_params(self):
        params = {
            "model": {"c": 1.0, "solver": "lbfgs", "max_iter": 100},
            "random_state": 42,
        }

        result = build_model_params(params)

        assert result == {
            "C": 1.0,
            "solver": "lbfgs",
            "max_iter": 100,
            "random_state": 42,
        }

    def test_different_hyperparameters(self):
        params = {
            "model": {"c": 0.5, "solver": "saga", "max_iter": 500},
            "random_state": 123,
        }

        result = build_model_params(params)

        assert result["C"] == 0.5
        assert result["solver"] == "saga"
        assert result["max_iter"] == 500
        assert result["random_state"] == 123

    def test_returns_exact_keys(self):
        params = {
            "model": {"c": 1.0, "solver": "lbfgs", "max_iter": 100},
            "random_state": 42,
        }

        result = build_model_params(params)

        expected_keys = {"C", "solver", "max_iter", "random_state"}
        assert set(result.keys()) == expected_keys

    def test_missing_model_key_raises_keyerror(self):
        params = {"random_state": 42}

        with pytest.raises(KeyError):
            build_model_params(params)

    def test_missing_random_state_raises_keyerror(self):
        params = {"model": {"c": 1.0, "solver": "lbfgs", "max_iter": 100}}

        with pytest.raises(KeyError):
            build_model_params(params)


class TestCreateModel:
    """Tests for create_model — создание LogisticRegression."""

    def test_default_params_create_model(self):
        model_params = {"C": 1.0, "solver": "lbfgs", "max_iter": 100, "random_state": 42}

        model = create_model(model_params)

        assert isinstance(model, LogisticRegression)
        assert model.C == 1.0
        assert model.solver == "lbfgs"
        assert model.max_iter == 100
        assert model.random_state == 42

    def test_custom_params(self):
        model_params = {"C": 0.01, "solver": "saga", "max_iter": 200, "random_state": 99}

        model = create_model(model_params)

        assert model.C == 0.01
        assert model.solver == "saga"
        assert model.max_iter == 200
        assert model.random_state == 99

    def test_model_is_fittable(self):
        """Модель должна обучаться без ошибок."""
        model_params = {"C": 1.0, "solver": "lbfgs", "max_iter": 100, "random_state": 42}
        model = create_model(model_params)

        X = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
        y = np.array([0, 1, 1, 0])

        model.fit(X, y)
        predictions = model.predict(X)

        assert len(predictions) == 4
        assert set(predictions).issubset({0, 1})

    def test_multiclass_model(self):
        """Модель должна работать с многоклассовой задачей."""
        model_params = {"C": 1.0, "solver": "lbfgs", "max_iter": 100, "random_state": 42}
        model = create_model(model_params)

        X = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1]])
        y = np.array([0, 1, 2, 0, 1, 2])

        model.fit(X, y)
        predictions = model.predict(X)

        assert len(predictions) == 6
        assert set(predictions).issubset({0, 1, 2})


class TestGetExperimentName:
    """Tests for get_experiment_name — генерация имени эксперимента."""

    def test_logreg_model(self):
        assert get_experiment_name("logreg") == "logreg-baseline"

    def test_bert_model(self):
        assert get_experiment_name("bert") == "bert-baseline"

    def test_model_with_underscore(self):
        assert get_experiment_name("xgb_model") == "xgb_model-baseline"

    def test_model_with_numbers(self):
        assert get_experiment_name("logreg2") == "logreg2-baseline"

    def test_suffix_is_baseline(self):
        assert get_experiment_name("any").endswith("-baseline")

    def test_format_is_model_baseline(self):
        """Имя формируется как {model_name}-baseline."""
        model_name = "custom_model_v2"
        expected = "custom_model_v2-baseline"

        assert get_experiment_name(model_name) == expected
