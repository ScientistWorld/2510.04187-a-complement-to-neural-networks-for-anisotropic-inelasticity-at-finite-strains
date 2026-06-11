#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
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

python method/run_constitutive_eval.py \
  --release data/downloads/NN_Ani_Inelastic \
  --output outputs/method \
  --materials iso ani \
  --elements 53 111 777

bash scripts/evaluate.sh outputs/method
