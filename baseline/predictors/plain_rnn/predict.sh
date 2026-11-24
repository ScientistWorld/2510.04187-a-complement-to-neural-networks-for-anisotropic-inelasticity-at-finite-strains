#!/bin/bash
# Baseline: the paper's released plain recurrent network (rnn) without physics priors.
set -e
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
exec python "$ROOT/baseline/predict_recurrent.py" --model rnn "$1" "$2"
