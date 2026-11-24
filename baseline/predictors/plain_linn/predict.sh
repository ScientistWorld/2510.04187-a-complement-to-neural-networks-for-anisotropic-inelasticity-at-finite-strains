#!/bin/bash
# Baseline: the paper's released plain recurrent network (linn) without physics priors.
set -e
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
exec python "$ROOT/baseline/predict_recurrent.py" --model linn "$1" "$2"
