from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


def split_dataset(
    df: pd.DataFrame, test_size: float, random_state: int, datadir: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splits dataset and saves it to parquets
    Returns:
      Tuple of DataFrames (train, test)
    """
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"],
    )

    datadir.mkdir(parents=True, exist_ok=True)

    train_df.to_parquet(path=datadir / "train.parquet", index=False)
    test_df.to_parquet(path=datadir / "test.parquet", index=False)

    return train_df, test_df


def main() -> None:
    with open(file="params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(stream=f)

    data_dir = Path(params["processed_dir"])
    df = pd.read_parquet(path=data_dir / "ag_news_proc.parquet")

    split_dataset(
        df=df,
        test_size=params["test_size"],
        random_state=params["random_state"],
        datadir=data_dir,
    )


if __name__ == "__main__":
    main()
