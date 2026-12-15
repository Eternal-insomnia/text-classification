import logging
import os
import time
from pathlib import Path

import joblib
import mlflow
import pandas as pd
import yaml
from dotenv import load_dotenv
from scipy.sparse import load_npz
from sklearn.linear_model import LogisticRegression

load_dotenv()

os.environ["AWS_ACCESS_KEY_ID"] = os.getenv(key="AWS_ACCESS_KEY_ID", default="access key not found")
os.environ["AWS_SECRET_ACCESS_KEY"] = os.getenv(
    key="AWS_SECRET_ACCESS_KEY", default="secret key not found"
)
os.environ["MLFLOW_S3_ENDPOINT_URL"] = os.getenv(
    key="RUSTFS_ENDPOINT", default="rustfs endpoint not found"
)

mlflow.set_tracking_uri(uri=os.getenv("MLFLOW_TRACKING_URI", default="sqlite:///mlflow.db"))
experiment_name = "logreg-baseline"
mlflow.set_experiment(experiment_name=experiment_name)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(name=__name__)


def train_model(model: LogisticRegression, X, y, out_dir: Path) -> None:
    logger.info(msg="Trainig LogReg model...")

    mlflow.sklearn.autolog(log_datasets=False, log_models=True)
    logger.info(msg=f"MLflow Tracking URI: {mlflow.get_tracking_uri()}")
    logger.info(msg=f"Active Experiment: {mlflow.get_experiment_by_name(name=experiment_name)}")

    start_time = time.time()

    model.fit(X, y)

    train_time = time.time() - start_time
    logger.info(msg=f"Train time {train_time:.2f}s")

    model_path = out_dir / "logreg.joblib"
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(value=model, filename=model_path)
    logger.info(msg=f"Saved model to {model_path}")


def main() -> None:
    with open(file="params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(stream=f)

    data_dir = Path(params["processed_dir"])
    out_dir = Path(params["output_dir"])

    X_train = load_npz(file=data_dir / "X_train.npz")
    y_train = pd.read_parquet(path=data_dir / "train.parquet")["label"].to_numpy()

    model_params = {
        "C": params["model"]["c"],
        "solver": params["model"]["solver"],
        "max_iter": params["model"]["max_iter"],
        "random_state": params["random_state"],
    }

    model = LogisticRegression(**model_params)

    train_model(model=model, X=X_train, y=y_train, out_dir=out_dir)


if __name__ == "__main__":
    main()
