from unittest.mock import MagicMock, patch

from text_classification.model_training.train import main


@patch("text_classification.model_training.train.mlflow.sklearn.autolog")
@patch("text_classification.model_training.train.mlflow.start_run")
@patch("text_classification.model_training.train.mlflow.set_experiment")
def test_train_creates_run_id_and_logs(
    mock_set_experiment, mock_start_run, mock_autolog, temp_project_dir
):
    # Настраиваем мок для start_run, чтобы он возвращал фейковый run_id
    mock_run = MagicMock()
    mock_run.info.run_id = "fake_run_id_12345"
    mock_start_run.return_value.__enter__.return_value = mock_run

    # Запускаем основную функцию
    main()

    # Проверяем, что файл run_id.txt создан и содержит правильный ID
    run_id_path = temp_project_dir / "outputs" / "report" / "run_id.txt"
    assert run_id_path.exists(), "run_id.txt должен быть создан"
    assert run_id_path.read_text().strip() == "fake_run_id_12345", (
        "run_id.txt должен содержать корректный ID"
    )
