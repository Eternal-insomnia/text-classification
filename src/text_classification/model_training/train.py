import argparse
import logging
from pathlib import Path

import pandas as pd
import yaml
from models import LogReg
from scipy.sparse import load_npz

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(name=__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datadir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    with open(file="params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(stream=f)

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
        case _:
            logger.error(msg="Model not found")
            raise ValueError(f"Unknown model '{params['model']['name']}'")


if __name__ == "__main__":
    main()
