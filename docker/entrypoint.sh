#!/bin/bash
set -e

echo "=== Running training script ==="
uv run python src/text_classification/model_training/train.py

echo "=== Training completed successfully ==="