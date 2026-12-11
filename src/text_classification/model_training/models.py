import logging
import time
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression


class LogReg:
    def define_logreg(c: float, max_iter: int, random_state: int) -> LogisticRegression:
        """Define a Logistic Regression classifier.
        Args:
            c: Inverse of regularization strength; must be a positive float.
            Like in support vector machines, smaller values specify stronger
            regularization. C=np.inf results in unpenalized logistic regression.
            max_iter: Maximum number of iterations taken for the solvers to converge.

        Returns:
            Logistic regression model.
        """
        model = LogisticRegression(C=c, max_iter=max_iter, random_state=random_state)

        return model

    def train_model(
        X_train, y_train, model: LogisticRegression, model_dir: Path
    ) -> LogisticRegression:
        """Trains and returns trained LR Model."""
        logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
        logger = logging.getLogger(name=__name__)

        start_time = time.time()

        model.fit(X=X_train, y=y_train)

        train_time = time.time() - start_time
        logger.info(msg=f"Train time {train_time:.2f}s")

        model_path = model_dir / "logreg.joblib"
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(value=model, filename=model_path)
        logger.info(msg=f"Saved model to {model_path}")

        return model
