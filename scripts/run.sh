#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

rm -rf checkpoints/scaled_constitutive outputs/scaled_method
rm -f scoring/scaled_retraining_scores.json
python method/train_scaled_constitutive.py \
  --materials iso \
  --elements 2 \
  --time-steps 40 \
  --pretrain-epochs 5 \
  --train-epochs 20 \
  --output checkpoints/scaled_constitutive

python method/run_constitutive_eval.py \
  --release data/downloads/NN_Ani_Inelastic \
  --output outputs/scaled_method \
  --checkpoint-root checkpoints/scaled_constitutive \
  --materials iso \
  --elements 53
python eval/evaluate_outputs.py \
  --outputs outputs/scaled_method \
  --scores scoring/scaled_retraining_scores.json

rm -rf outputs/method
bash scripts/method.sh
python validate.py --compare
