#!/bin/bash
# Run the paper's proposed method.
#
# The method is delivered as two predictors (gym predictor interface, see
# briefing/evaluation.md), both backed by the authors' released paper-scale
# checkpoints (10,000 epochs on the PWTEH histories, method/upstream code):
#   outputs/constitutive_liquid/predict.sh   N_Consti^LiNN (auxiliary LiNN update)
#   outputs/constitutive_expm/predict.sh     N_Consti^Exp  (explicit exponential map)
# This script checks the release is unpacked and scores both predictors on the
# visible validation histories (scoring/scores.json).
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

if [ ! -d data/downloads/NN_Ani_Inelastic ]; then
  if [ -f data/downloads/NN_Ani_Inelastic.zip ]; then
    unzip -q data/downloads/NN_Ani_Inelastic.zip -d data/downloads
  else
    echo "Missing data/downloads/NN_Ani_Inelastic. Run scripts/download.sh on an internet-connected node first." >&2
    exit 1
  fi
fi

for v in liquid expm; do
  test -x outputs/constitutive_$v/predict.sh || { echo "missing outputs/constitutive_$v/predict.sh" >&2; exit 1; }
done

bash scripts/evaluate.sh outputs scoring/scores.json
