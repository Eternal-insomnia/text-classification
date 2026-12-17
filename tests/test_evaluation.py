import numpy as np

from text_classification.model_training.evaluation import (
    calculate_metrics,
    generate_report_filename,
    should_register_model,
)


class TestCalculateMetrics:
    """Tests for calculate_metrics — чистая функция, никаких внешних зависимостей."""

    def test_perfect_predictions(self):
        """Все предсказания верны → test_accuracy_score=1.0, precision/recall/f1=1.0."""
        y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])

        metrics = calculate_metrics(y_true, y_pred)

        assert metrics["test_accuracy_score"] == 1.0
        assert metrics["test_precision_macro"] == 1.0
        assert metrics["test_recall_macro"] == 1.0
        assert metrics["test_f1_macro"] == 1.0

    def test_random_predictions(self):
        """Частично верные предсказания → метрики < 1.0."""
        y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        y_pred = np.array([0, 1, 0, 1, 0, 1, 0, 1, 1, 1])

        metrics = calculate_metrics(y_true, y_pred)

        # test_accuracy_score: 7/10 = 0.7
        assert metrics["test_accuracy_score"] == 0.7
        # precision/recall/f1 должны быть в диапазоне (0, 1)
        assert 0 < metrics["test_precision_macro"] < 1.0
        assert 0 < metrics["test_recall_macro"] < 1.0
        assert 0 < metrics["test_f1_macro"] < 1.0

    def test_all_wrong_predictions(self):
        """Все предсказания неверны → test_accuracy_score=0.0."""
        y_true = np.array([0, 0, 0, 0, 0])
        y_pred = np.array([1, 1, 1, 1, 1])

        metrics = calculate_metrics(y_true, y_pred)

        assert metrics["test_accuracy_score"] == 0.0
        assert metrics["test_precision_macro"] == 0.0
        assert metrics["test_recall_macro"] == 0.0
        assert metrics["test_f1_macro"] == 0.0

    def test_multiclass(self):
        """Многоклассовая классификация (3 класса)."""
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 1, 2, 0])

        metrics = calculate_metrics(y_true, y_pred)

        assert isinstance(metrics["test_accuracy_score"], float)
        assert 0 <= metrics["test_accuracy_score"] <= 1.0
        assert "test_precision_macro" in metrics
        assert "test_recall_macro" in metrics
        assert "test_f1_macro" in metrics

    def test_metrics_rounded_to_4_decimals(self):
        """Метрики округляются до 4 знаков после запятой."""
        rng = np.random.RandomState(42)
        y_true = rng.randint(0, 2, size=100)
        y_pred = rng.randint(0, 2, size=100)

        metrics = calculate_metrics(y_true, y_pred)

        for key, value in metrics.items():
            # Проверяем, что значение имеет не более 4 знаков после запятой
            assert round(value, 4) == value

    def test_single_class_predictions(self):
        """Все предсказания одного класса при разных истинных метках."""
        y_true = np.array([0, 1, 0, 1, 0])
        y_pred = np.array([0, 0, 0, 0, 0])

        metrics = calculate_metrics(y_true, y_pred)

        assert metrics["test_accuracy_score"] == 0.6  # 3 из 5 верны
        assert metrics["test_f1_macro"] >= 0.0  # не должно быть NaN/inf

    def test_returns_dict_with_expected_keys(self):
        """Функция возвращает словарь с ровно 4 ключами."""
        y_true = np.array([0, 1])
        y_pred = np.array([1, 0])

        metrics = calculate_metrics(y_true, y_pred)

        expected_keys = {
            "test_accuracy_score",
            "test_precision_macro",
            "test_recall_macro",
            "test_f1_macro",
        }
        assert set(metrics.keys()) == expected_keys


class TestShouldRegisterModel:
    """Tests for should_register_model — проверка логики порога."""

    def test_accuracy_equals_threshold(self):
        """test_accuracy_score == threshold → True."""
        assert should_register_model(0.85, 0.85) is True

    def test_accuracy_above_threshold(self):
        """test_accuracy_score > threshold → True."""
        assert should_register_model(0.90, 0.85) is True

    def test_accuracy_below_threshold(self):
        """test_accuracy_score < threshold → False."""
        assert should_register_model(0.80, 0.85) is False

    def test_zero_threshold(self):
        """Любая неотрицательная test_accuracy_score при threshold=0 → True."""
        assert should_register_model(0.0, 0.0) is True
        assert should_register_model(1.0, 0.0) is True

    def test_high_threshold(self):
        """Очень высокий порог → False."""
        assert should_register_model(0.99, 1.0) is False

    def test_edge_case_low_accuracy(self):
        """Низкая test_accuracy_score, низкий порог."""
        assert should_register_model(0.10, 0.05) is True
        assert should_register_model(0.10, 0.15) is False


class TestGenerateReportFilename:
    """Tests for generate_report_filename."""

    def test_default_model_name(self):
        assert generate_report_filename("logreg") == "logreg_report.csv"

    def test_model_name_with_underscore(self):
        assert generate_report_filename("bert_base") == "bert_base_report.csv"

    def test_model_name_with_dashes(self):
        assert generate_report_filename("xlnet-large") == "xlnet-large_report.csv"

    def test_extension_is_csv(self):
        assert generate_report_filename("any_model").endswith(".csv")
