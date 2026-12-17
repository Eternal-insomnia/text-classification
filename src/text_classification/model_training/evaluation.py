import logging
import os
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import onnxruntime as rt
import pandas as pd
import seaborn as sns
import yaml
from dotenv import load_dotenv
from mlflow.exceptions import MlflowException
from scipy.sparse import load_npz
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def calculate_metrics(y_true, y_pred) -> dict[str, float]:
    """Calculate classification metrics without side effects."""
    return {
        "test_accuracy_score": round(float(accuracy_score(y_true, y_pred)), 4),
        "test_precision_macro": round(
            float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "test_recall_macro": round(
            float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "test_f1_macro": round(
            float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
    }


def should_register_model(accuracy: float, threshold: float) -> bool:
    """Determine whether the model should be registered based on accuracy threshold."""
    return accuracy >= threshold


def main() -> None:
    load_dotenv()

    os.environ["AWS_ACCESS_KEY_ID"] = os.getenv("AWS_ACCESS_KEY_ID", "access key not found")
    os.environ["AWS_SECRET_ACCESS_KEY"] = os.getenv("AWS_SECRET_ACCESS_KEY", "secret key not found")
    os.environ["MLFLOW_S3_ENDPOINT_URL"] = os.getenv("RUSTFS_ENDPOINT", "rustfs endpoint not found")

    mlflow.set_tracking_uri(uri=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))

    with open("params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    data_dir = Path(params["processed_dir"])
    out_dir = Path(params["output_dir"])
    model_name = params["model"]["name"]
    accuracy_threshold = float(params["accuracy_threshold"])
    registered_model_name = f"text-classification-{model_name}"

    # MLflow run ID
    run_id_path = out_dir / "run_id.txt"
    if not run_id_path.exists():
        raise FileNotFoundError(
            f"Run ID file not found at {run_id_path}. Run the 'train' stage first."
        )

    run_id = run_id_path.read_text().strip()
    logger.info(f"Loaded MLflow Run ID: {run_id}")

    # load onnx MLflow model
    model_uri = f"runs:/{run_id}/{model_name}"
    logger.info(f"Loading ONNX model from MLflow: {model_uri}")

    # Скачиваем артефакт модели локально
    local_model_path = mlflow.artifacts.download_artifacts(artifact_uri=model_uri)
    # mlflow.onnx.log_model всегда сохраняет файл внутри директории артефакта как "model.onnx"
    onnx_file_path = os.path.join(local_model_path, "model.onnx")

    # Инициализируем сессию ONNX Runtime
    sess = rt.InferenceSession(onnx_file_path)
    input_name = sess.get_inputs()[0].name
    # Для LogisticRegression первый выходной тензор содержит предсказанный класс
    output_name = sess.get_outputs()[0].name

    X_test = load_npz(data_dir / "X_test.npz")
    y_test = pd.read_parquet(data_dir / "test.parquet")["label"].to_numpy()

    # ONNX модель ожидает плотный массив (dense) с типом float32
    X_test_dense = X_test.toarray().astype(np.float32)

    # Получаем предсказания
    raw_pred = sess.run([output_name], {input_name: X_test_dense})[0]
    # Явно приводим к numpy.ndarray, чтобы удовлетворить type checker (ty/pyright/mypy)
    pred_onnx = np.asarray(raw_pred)
    y_pred = pred_onnx.flatten().astype(y_test.dtype)

    # calc metrics
    metrics = calculate_metrics(y_test, y_pred)
    logger.info(f"Results for {model_name}:\n{metrics}")

    # log metrics and artifacts
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(metrics)

        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        report_df = pd.DataFrame(report).transpose()
        report_path = out_dir / "test_report.csv"
        report_df[["precision", "recall", "f1-score"]] = report_df[
            ["precision", "recall", "f1-score"]
        ].round(4)
        report_df.to_csv(report_path)
        mlflow.log_artifact(str(report_path))

        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(data=cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title("Confusion Matrix")
        plt.tight_layout()

        cm_path = out_dir / "test_confusion_matrix.png"
        fig.savefig(cm_path, dpi=150)
        mlflow.log_artifact(str(cm_path))
        plt.close(fig)

        # model registry logic
        if should_register_model(metrics["test_accuracy_score"], accuracy_threshold):
            logger.info(
                f"Accuracy {metrics['test_accuracy_score']} >= {accuracy_threshold}. Attempting to register model..."
            )
            client = mlflow.tracking.MlflowClient()

            try:
                model_version = mlflow.register_model(
                    model_uri=model_uri, name=registered_model_name
                )
                new_version = model_version.version
                logger.info(f"Successfully registered model version {new_version}")

                # 1. Всегда назначаем алиас challenger новой прошедшей порог модели
                client.delete_registered_model_alias(name=registered_model_name, alias="challenger")
                client.set_registered_model_alias(
                    name=registered_model_name, alias="challenger", version=new_version
                )
                logger.info(f"Assigned alias 'challenger' to version {new_version}")

                # 2. Проверяем текущего champion
                try:
                    champion_version = client.get_model_version_by_alias(
                        name=registered_model_name, alias="champion"
                    )
                    champion_run_id = champion_version.run_id

                    if champion_run_id is None:
                        logger.warning(
                            "Current champion has no run_id. Promoting new model to champion by default."
                        )
                        client.delete_registered_model_alias(
                            name=registered_model_name, alias="challenger"
                        )
                        client.set_registered_model_alias(
                            name=registered_model_name, alias="champion", version=new_version
                        )
                    else:
                        champion_metrics = client.get_run(champion_run_id).data.metrics
                        champion_acc = float(champion_metrics.get("test_accuracy_score", 0.0))

                        logger.info(
                            f"Current champion is version {champion_version.version} with accuracy {champion_acc}"
                        )

                        if metrics["test_accuracy_score"] > champion_acc:
                            client.delete_registered_model_alias(
                                name=registered_model_name, alias="challenger"
                            )
                            client.delete_registered_model_alias(
                                name=registered_model_name, alias="champion"
                            )
                            client.set_registered_model_alias(
                                name=registered_model_name, alias="champion", version=new_version
                            )
                            logger.info(
                                f"New model accuracy ({metrics['test_accuracy_score']}) > champion accuracy ({champion_acc}). "
                                f"Assigned alias 'champion' to version {new_version}."
                            )
                        else:
                            logger.info(
                                f"New model accuracy ({metrics['test_accuracy_score']}) <= champion accuracy ({champion_acc}). "
                                f"Model remains as 'challenger'."
                            )
                except MlflowException:
                    # Если алиас champion ещё не существует (это первая успешная модель), назначаем его
                    client.set_registered_model_alias(
                        name=registered_model_name, alias="champion", version=new_version
                    )
                    logger.info(
                        f"No existing champion found. Assigned alias 'champion' to version {new_version}"
                    )

            except MlflowException as e:
                logger.error(f"MLflow registration failed: {e}")
                raise RuntimeError("Pipeline failed due to MLflow registration error.") from e
        else:
            logger.warning(
                f"Accuracy {metrics['test_accuracy_score']} < {accuracy_threshold}. Model NOT registered."
            )


if __name__ == "__main__":
    main()
