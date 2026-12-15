from pathlib import Path

import pandas as pd
import yaml
from joblib import dump
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer


def main():
    with open(file="params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(stream=f)

    data_dir = Path(params["processed_dir"])
    df_train = pd.read_parquet(path=data_dir / "train.parquet")
    df_test = pd.read_parquet(path=data_dir / "test.parquet")

    vectorizer = TfidfVectorizer(
        max_features=params["vectorizer"]["max_features"],
        ngram_range=tuple(params["vectorizer"]["ngram_range"]),
        sublinear_tf=params["vectorizer"]["sublinear_tf"],
    )
    X_train = vectorizer.fit_transform(raw_documents=df_train["text"])
    X_test = vectorizer.transform(raw_documents=df_test["text"])

    dump(value=vectorizer, filename=data_dir / "vectorizer.joblib")
    save_npz(file=data_dir / "X_train.npz", matrix=X_train)
    save_npz(file=data_dir / "X_test.npz", matrix=X_test)


if __name__ == "__main__":
    main()
