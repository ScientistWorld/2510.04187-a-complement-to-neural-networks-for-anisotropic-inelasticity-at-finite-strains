#!/bin/bash
# Visible validation: score every method on disk on the validation histories.
#
# Usage: bash scripts/evaluate_train.sh            (scores every outputs/<name>/predict.sh)
#        bash scripts/evaluate_train.sh <methods_root> <scores_path>

set -e

cd /home/user

mkdir -p scoring

METHODS_ROOT="${1:-outputs}"
SCORES_PATH="${2:-scoring/scores_train.json}"
python eval/train/evaluate.py --methods-root "$METHODS_ROOT" --scores "$SCORES_PATH"
