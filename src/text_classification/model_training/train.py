import argparse
import logging
from pathlib import Path

import mlflow
import pandas as pd
import yaml
from models import LogReg
from scipy.sparse import load_npz

from text_classification.mlflow_tracking import configure_mlflow

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(name=__name__)


def _log_params(params: dict) -> None:
    """Log all parameters from params.yaml to MLflow."""
    for section, values in params.items():
        if isinstance(values, dict):
            for key, value in values.items():
                mlflow.log_param(f"{section}.{key}", value)
        else:
            mlflow.log_param(section, values)


def _log_model_to_mlflow(model, model_name: str) -> None:
    """Log trained model to MLflow, silently skipping on failure."""
    try:
        with mlflow.start_run():
            mlflow.sklearn.log_model(
                sk_model=model,
                name=model_name,
            )
    except Exception:
        logger.warning(msg="MLflow model logging failed, continuing without it")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datadir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    with open(file="params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(stream=f)

    configure_mlflow()

    try:
        with mlflow.start_run():
            _log_params(params)
    except Exception:
        logger.warning(msg="MLflow parameter logging failed, continuing without it")

    X_train = load_npz(file=args.datadir / "X_train.npz")
    y_train = pd.read_parquet(path=args.datadir / "train.parquet")["label"]

    match params["model"]["name"]:
        case "logreg":
            logger.info(msg="Trainig LogReg model...")
            model = LogReg.define_logreg(
                c=params["model"]["c"],
                max_iter=params["model"]["max_iter"],
                random_state=params["random_state"],
            )
            LogReg.train_model(X_train, y_train, model, model_dir=args.out)
            _log_model_to_mlflow(model, params["model"]["name"])
        case _:
            logger.error(msg="Model not found")
            raise ValueError(f"Unknown model '{params['model']['name']}'")


if __name__ == "__main__":
    main()
