#!/bin/bash
# Compute job for train/test split scoring of the frozen final method.

set -e

cd /home/user

rm -rf outputs/method
rm -f scoring/scores_train.json scoring/scores_test.json

if [ ! -d data/downloads/NN_Ani_Inelastic ]; then
  if [ -f data/downloads/NN_Ani_Inelastic.zip ]; then
    unzip -q data/downloads/NN_Ani_Inelastic.zip -d data/downloads
  else
    echo "Missing data/downloads/NN_Ani_Inelastic. Run scripts/download.sh before submitting jobs." >&2
    exit 1
  fi
fi

python method/run_constitutive_eval.py \
  --release data/downloads/NN_Ani_Inelastic \
  --output outputs/method \
  --materials iso ani \
  --elements 53 111 777

bash scripts/evaluate_train.sh outputs/method scoring/scores_train.json
bash scripts/evaluate_test.sh outputs/method scoring/scores_test.json
