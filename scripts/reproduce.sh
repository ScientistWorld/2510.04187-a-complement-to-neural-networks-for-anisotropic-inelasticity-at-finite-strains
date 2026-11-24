#!/bin/bash
# Reproduce the reference end-to-end (runs inside the compute container).
#
#   1. baselines (released plain RNN / LiNN) on validation and test histories
#   2. the paper's method (released constitutive checkpoints) on validation
#   3. scoring/scores_train.json and scoring/scores_test.json for every method
#      under outputs/ (the reference predictors)
#   4. python validate.py
#
# Assumes data/downloads is populated (scripts/download.sh).

set -e

cd /home/user

bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py
