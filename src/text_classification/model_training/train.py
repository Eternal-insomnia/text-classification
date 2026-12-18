import logging
import os
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv
from scipy.sparse import load_npz
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.linear_model import LogisticRegression

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(name=__name__)


def build_model_params(params: dict) -> dict:
    """Extract model hyperparameters from the params.yaml dict."""
    return {
        "C": params["model"]["c"],
        "solver": params["model"]["solver"],
        "max_iter": params["model"]["max_iter"],
        "random_state": params["random_state"],
    }


def create_model(model_params: dict) -> LogisticRegression:
    """Create a LogisticRegression model with given parameters."""
    return LogisticRegression(**model_params)


def get_experiment_name(model_name: str) -> str:
    """Generate experiment name from model name."""
    return f"{model_name}-baseline"


def main() -> None:
    load_dotenv()

    os.environ["AWS_ACCESS_KEY_ID"] = os.getenv("AWS_ACCESS_KEY_ID", "access key not found")
    os.environ["AWS_SECRET_ACCESS_KEY"] = os.getenv("AWS_SECRET_ACCESS_KEY", "secret key not found")
    os.environ["MLFLOW_S3_ENDPOINT_URL"] = os.getenv("MLFLOW_S3_ENDPOINT_URL", "rustfs endpoint not found")

    mlflow.set_tracking_uri(uri=os.getenv("MLFLOW_TRACKING_URI", default="sqlite:///mlflow.db"))

    with open(file="params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(stream=f)

    data_dir = Path(params["processed_dir"])
    out_dir = Path(params["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    X_train = load_npz(file=data_dir / "X_train.npz")
    X_train = X_train.astype(np.float32)
    y_train = pd.read_parquet(path=data_dir / "train.parquet", columns=["label"]).to_numpy().ravel()

    model_params = build_model_params(params)
    model = create_model(model_params)
    model_name = params["model"]["name"]

    logger.info(msg="Training LogReg model...")
    logger.info(msg=f"MLflow Tracking URI: {mlflow.get_tracking_uri()}")

    experiment_name = get_experiment_name(model_name)
    mlflow.set_experiment(experiment_name=experiment_name)

    with mlflow.start_run(run_name=f"{model_name}_train") as run:
        run_id = run.info.run_id
        logger.info(msg=f"MLflow run ID: {run_id}")

        (out_dir / "run_id.txt").write_text(run_id)
        logger.info(f"Saved run_id to {out_dir / 'run_id.txt'}")

        # Отключаем автосохранение sklearn-модели, так как будем сохранять ONNX
        # mlflow.sklearn.autolog(log_datasets=False, log_models=False)
        mlflow.log_params(model_params)

        start_time = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start_time
        logger.info(f"Train time {train_time:.2f}s")

        logger.info("Converting model to ONNX format...")
        # Определяем тип входных данных. ONNX будет ожидать плотный (dense) массив float32.
        initial_type = [("float_input", FloatTensorType([None, X_train.shape[1]]))]
        onnx_model = convert_sklearn(model, initial_types=initial_type, target_opset=12)

        # Сохраняем ONNX модель локально как артефакт этапа
        onnx_path = out_dir / f"{model_name}.onnx"
        with open(onnx_path, "wb") as f:
            f.write(onnx_model.SerializeToString())
        logger.info(f"Saved ONNX model locally to {onnx_path}")

        mlflow.onnx.log_model(onnx_model, name=model_name)
        logger.info("Model successfully trained and logged to MLflow as ONNX.")


if __name__ == "__main__":
    main()
