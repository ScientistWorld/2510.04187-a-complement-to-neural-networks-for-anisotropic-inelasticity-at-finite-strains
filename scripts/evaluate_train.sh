#!/bin/bash
# Visible train-slice evaluation.
#
# Mirrors scripts/evaluate.sh: read method outputs and write a scores JSON.
# Defaults intentionally differ only in the score filename and eval code path.

set -e

cd /home/user

mkdir -p scoring

OUTPUT_DIR="${1:-outputs/method}"
SCORES_PATH="${2:-scoring/scores_train.json}"
python eval/train/evaluate.py --outputs "$OUTPUT_DIR" --scores "$SCORES_PATH"
