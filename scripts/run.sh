#!/bin/bash
# Hardening job (2nd pass):
#   1. diagnose where the reference predictors diverge (first-pass cases and
#      all 710 distinct released training histories)
#   2. rebuild the unseen-loading test cases / validation set (load levels in
#      the training range, ramp rates <= 2x the training program's fastest),
#      re-verify the reference law, diagnose the new cases
#   3. reference, baselines, shortcuts, sabotage and variants through the
#      hidden test (redteam/hardening/run_checks.sh)
set -u
cd /home/user

if [ ! -d data/downloads/NN_Ani_Inelastic/01_NN ]; then
  unzip -q -o data/downloads/NN_Ani_Inelastic.zip 'NN_Ani_Inelastic/01_NN/*' 'NN_Ani_Inelastic/03_RNN/*' \
    -d data/downloads || exit 1
fi
R=redteam/hardening/results
echo "nproc=$(nproc) cpu.max=$(cat /sys/fs/cgroup/cpu.max 2>/dev/null)"
mkdir -p "$R" tmp/hardening

if [ ! -f "$R/diagnose_v1.json" ]; then
  rm -rf "$R"/* tmp/hardening/*
  python -u redteam/hardening/lib/diagnose.py --cases tmp/hardening_run1/test_cases_v1.json --train \
    --out "$R/diagnose_v1.json" > tmp/hardening/diag_v1.log 2>&1
  grep -v Warning tmp/hardening/diag_v1.log | tail -n 20
fi

if [ ! -f "$R/build_summary.json" ]; then
  python -u eval/test/build_cases.py --summary "$R/build_summary.json" > tmp/hardening/build.log 2>&1
  rc=$?
  tail -n 60 tmp/hardening/build.log
  [ $rc -eq 0 ] || exit 1
fi

if [ ! -f "$R/diagnose_v2.json" ]; then
  python -u redteam/hardening/lib/diagnose.py --cases eval/test/test_cases.json \
    --out "$R/diagnose_v2.json" > tmp/hardening/diag_v2.log 2>&1
  grep -v Warning tmp/hardening/diag_v2.log | tail -n 12
fi

bash redteam/hardening/run_checks.sh
