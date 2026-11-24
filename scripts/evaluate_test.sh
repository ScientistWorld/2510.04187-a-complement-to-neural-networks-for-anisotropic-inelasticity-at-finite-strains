#!/bin/bash
# Hidden test: score every method on disk on unseen loading histories.
#
# Usage: bash scripts/evaluate_test.sh            (scores every outputs/<name>/predict.sh)
#        bash scripts/evaluate_test.sh <methods_root> <scores_path>
#
# Every directory under the methods root that contains predict.sh is a method.
# The evaluator writes the request histories, runs each predictor, and only then
# builds the reference stresses in memory.  Any stale score file is removed
# first; if the evaluator itself dies, every method is written at its worst
# value instead of leaving a partial or foreign file behind.

cd /home/user

mkdir -p scoring

METHODS_ROOT="${1:-outputs}"
SCORES_PATH="${2:-scoring/scores_test.json}"

rm -f "$SCORES_PATH"
if ! python eval/test/evaluate.py --methods-root "$METHODS_ROOT" --scores "$SCORES_PATH" \
      ${EVAL_TEST_DETAILS:+--details "$EVAL_TEST_DETAILS"} ${EVAL_TEST_LOGS:+--log-dir "$EVAL_TEST_LOGS"}; then
  echo "eval/test/evaluate.py failed; writing worst values for every method" >&2
  python eval/test/evaluate.py --methods-root "$METHODS_ROOT" --scores "$SCORES_PATH" --fail-all
  exit 1
fi
