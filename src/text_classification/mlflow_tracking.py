"""MLflow tracking configuration for text-classification project."""

import os

from dotenv import load_dotenv

load_dotenv()

# Local SQLite tracking database
_TRACKING_URI = "sqlite:///mlflow.db"

# RUSTFS S3-compatible artifact storage
_RUSTFS_ENDPOINT = os.getenv("RUSTFS_ENDPOINT", "http://localhost:9000")
_RUSTFS_ACCESS_KEY = os.getenv("RUSTFS_ACCESS_KEY", "admin")
_RUSTFS_SECRET_KEY = os.getenv("RUSTFS_SECRET_KEY", "12345678")
_MLFLOW_BUCKET = os.getenv("MLFLOW_BUCKET", "mlflow-artifacts")


def get_tracking_uri() -> str:
    """Return the MLflow tracking URI (SQLite backend)."""
    return _TRACKING_URI


def get_artifact_uri() -> str:
    """Return the MLflow artifact URI pointing to RUSTFS S3 bucket."""
    return f"s3://{_MLFLOW_BUCKET}/"


def get_s3_endpoint() -> str:
    """Return the RUSTFS S3 endpoint URL."""
    return _RUSTFS_ENDPOINT


def configure_mlflow() -> None:
    """Configure MLflow with SQLite tracking and RUSTFS artifact storage.

    Sets environment variables for MLflow's S3 client and configures
    the tracking URI to use SQLite for metadata storage.
    """
    import mlflow

    # Set S3-specific environment variables for MLflow
    os.environ["MLFLOW_S3_ENDPOINT_URL"] = _RUSTFS_ENDPOINT
    os.environ["AWS_ACCESS_KEY_ID"] = _RUSTFS_ACCESS_KEY
    os.environ["AWS_SECRET_ACCESS_KEY"] = _RUSTFS_SECRET_KEY

    # Set tracking URI to SQLite for metadata storage
    mlflow.set_tracking_uri(_TRACKING_URI)


def get_mlflow_client():
    """Return an MLflow client instance."""
    import mlflow

    return mlflow.tracking.MlflowClient()
