import logging
import os
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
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


def generate_report_filename(model_name: str) -> str:
    """Generate report artifact filename for a given model."""
    return f"{model_name}_report.csv"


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

    # load MLflow model
    model_uri = f"runs:/{run_id}/model"
    logger.info(f"Loading model from MLflow: {model_uri}")
    model = mlflow.sklearn.load_model(model_uri)

    X_test = load_npz(data_dir / "X_test.npz")
    y_test = pd.read_parquet(data_dir / "test.parquet")["label"].to_numpy()
    y_pred = model.predict(X_test)

    # calc metrics
    metrics = calculate_metrics(y_test, y_pred)
    logger.info(f"Results for {model_name}:\n{metrics}")

    # log metrics and artifacts
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(metrics)

        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        report_df = pd.DataFrame(report).transpose()
        report_path = out_dir / generate_report_filename(model_name)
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

        cm_path = out_dir / f"{model_name}_confusion_matrix.png"
        fig.savefig(cm_path, dpi=150)
        mlflow.log_artifact(str(cm_path))
        plt.close(fig)

        # model registry
        new_accuracy = metrics["test_accuracy_score"]
        if should_register_model(new_accuracy, accuracy_threshold):
            logger.info(
                f"Accuracy {new_accuracy} >= {accuracy_threshold}. Attempting to register model..."
            )
            client = mlflow.tracking.MlflowClient()

            try:
                model_version = mlflow.register_model(
                    model_uri=model_uri, name=registered_model_name
                )
                logger.info(f"Successfully registered model version {model_version.version}")

                # Проверяем текущего чемпиона
                champion_accuracy = -1.0
                try:
                    current_champion = client.get_model_version_by_alias(
                        name=registered_model_name, alias="champion"
                    )
                    if current_champion.run_id:
                        champion_run = client.get_run(current_champion.run_id)
                        champion_accuracy = champion_run.data.metrics.get(
                            "test_accuracy_score", -1.0
                        )
                    else:
                        logger.warning(
                            "Current champion has no run_id. Defaulting champion accuracy to -1.0."
                        )
                except MlflowException as e:
                    logger.info(
                        f"No current champion found or error fetching it: {e}. "
                        "Defaulting champion accuracy to -1.0."
                    )

                # Назначаем алиас champion только если новая модель строго превосходит текущую
                if new_accuracy > champion_accuracy:
                    client.set_registered_model_alias(
                        name=registered_model_name, alias="champion", version=model_version.version
                    )
                    logger.info(
                        f"Successfully assigned alias 'champion' to version {model_version.version} "
                        f"(new accuracy {new_accuracy} > champion accuracy {champion_accuracy})"
                    )
                else:
                    logger.info(
                        f"Model version {model_version.version} accuracy ({new_accuracy}) does not exceed "
                        f"current champion accuracy ({champion_accuracy}). Champion alias remains unchanged."
                    )

            except MlflowException as e:
                logger.error(f"MLflow registration failed: {e}")
                raise RuntimeError("Pipeline failed due to MLflow registration error.") from e
        else:
            logger.warning(f"Accuracy {new_accuracy} < {accuracy_threshold}. Model NOT registered.")


if __name__ == "__main__":
    main()
