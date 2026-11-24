#!/bin/bash
# Reproduce the reference end to end (baselines, the paper's method as
# predictors, validation and hidden-test scores, validate.py).
# The hardening checks of iteration 11 are in redteam/hardening/run_checks.sh
# and redteam/hardening/run_final.sh (see HARDENING.md).
set -e
cd /home/user
if [ ! -d data/downloads/NN_Ani_Inelastic/01_NN ]; then
  unzip -q -o data/downloads/NN_Ani_Inelastic.zip 'NN_Ani_Inelastic/01_NN/*' 'NN_Ani_Inelastic/03_RNN/*' \
    -d data/downloads
fi
bash scripts/reproduce.sh
