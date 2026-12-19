#!/bin/bash
set -e

echo "=== 1. Pulling input data from S3 ==="
# Скачиваем конкретные файлы, необходимые для этой стадии
uv run dvc pull -r storage data/processed/X_train.npz
uv run dvc pull -r storage data/processed/train.parquet

echo "=== 2. Running training script ==="
uv run python src/text_classification/model_training/train.py

echo "=== 3. Adding output to DVC ==="
uv run dvc commit -f train

echo "=== 4. Pushing output to S3 ==="
uv run dvc push -r storage

echo "=== Training pipeline completed successfully ==="