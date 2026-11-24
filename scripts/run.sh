#!/bin/bash
# Hardening job: build the unseen-loading test cases and validation set,
# verify the reference law against the released histories, then run the
# reference, baselines, shortcuts, sandboxed sabotage and variants through
# the hidden test (redteam/hardening/run_checks.sh).
set -u
cd /home/user

if [ ! -d data/downloads/NN_Ani_Inelastic/01_NN ]; then
  unzip -q -o data/downloads/NN_Ani_Inelastic.zip 'NN_Ani_Inelastic/01_NN/*' 'NN_Ani_Inelastic/03_RNN/*' \
    -d data/downloads || exit 1
fi
mkdir -p redteam/hardening/results tmp/hardening
echo "nproc=$(nproc)"
if [ ! -f redteam/hardening/results/build_summary.json ]; then
  python -u eval/test/build_cases.py --summary redteam/hardening/results/build_summary.json \
    > tmp/hardening/build.log 2>&1
  rc=$?
  cat tmp/hardening/build.log
  [ $rc -eq 0 ] || exit 1
fi
bash redteam/hardening/run_checks.sh
