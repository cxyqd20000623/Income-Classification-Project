#!/usr/bin/env bash
set -e

# Usage:
#   bash scripts/run_lr.sh data/dataset.csv config.yaml
# Defaults:
#   DATA_PATH=data/dataset.csv
#   CONFIG_PATH=config.yaml
#
# This version trains Logistic Regression baseline (no tuning).

DATA_PATH=${1:-data/dataset.csv}
CONFIG_PATH=${2:-config.yaml}

python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt

# Train Logistic Regression baseline
python src/train.py --data "$DATA_PATH" --config "$CONFIG_PATH" --model lr

# Evaluate on saved test artifacts
python src/evaluate.py --config "$CONFIG_PATH"
