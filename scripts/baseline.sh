#!/bin/bash
# Run the paper's baselines: the released plain RNN and plain Liquid NN
# (recurrent networks without physics priors, 03_RNN of the Zenodo release),
# through the same predictor interface and evaluators as the method.
#
#   scoring/baseline_scores.json        visible validation histories
#   scoring/baseline_scores_test.json   hidden test histories (designer check)
#
# Usage:
#   bash scripts/baseline.sh

set -e

cd /home/user

bash scripts/evaluate.sh baseline/predictors scoring/baseline_scores.json
bash scripts/evaluate_test.sh baseline/predictors scoring/baseline_scores_test.json
