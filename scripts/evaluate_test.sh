#!/bin/bash
# Held-out test-slice evaluation.
#
# Mirrors scripts/evaluate.sh: read method outputs and write a scores JSON.
# The test evaluator scores the same method entries as scoring/scores_train.json
# when that file is present; otherwise it enumerates methods from the outputs.

set -e

cd /home/user

mkdir -p scoring

OUTPUT_DIR="${1:-outputs/method}"
SCORES_PATH="${2:-scoring/scores_test.json}"
python eval/test/evaluate.py --outputs "$OUTPUT_DIR" --scores "$SCORES_PATH"
