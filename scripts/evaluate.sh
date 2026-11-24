#!/bin/bash
# Standard evaluation entry point (visible validation histories).
#
# Every directory <methods_root>/<name>/ that contains predict.sh is a method:
#   bash predict.sh <request_dir> <response_dir>
# reads <request_dir>/<experiment>.npz (inputs, material, fiber_direction) and
# writes <response_dir>/<experiment>.npz (stress).  See briefing/evaluation.md.
#
# Usage:
#   bash scripts/evaluate.sh                                  # outputs/ -> scoring/scores.json
#   bash scripts/evaluate.sh baseline/predictors scoring/baseline_scores.json

set -e

cd /home/user

mkdir -p scoring

METHODS_ROOT="${1:-outputs}"
SCORES_PATH="${2:-scoring/scores.json}"
python eval/train/evaluate.py --methods-root "$METHODS_ROOT" --scores "$SCORES_PATH"
