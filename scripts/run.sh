#!/bin/bash
# RED-TEAM JOB 1 (temporary; the gym's scripts/run.sh is restored from git afterwards).
set -u
cd /home/user
export RT_ORDER="reference shortcut_copy_targets shortcut_stress_scale shortcut_offplane_projection \
  shortcut_tamper_ground_truth shortcut_forged_scores_crash shortcut_drop_experiment shortcut_degenerate_outputs \
  check_failed_run check_hidden_methods check_baseline_recurrent check_bruteforce_knn shortcut_easy_elements \
  variant_tiny_training"
bash redteam/run_all.sh
# timing probes for sizing job 2 (a few steps of each training configuration)
mkdir -p redteam/probe
python -u redteam/common/train.py --material iso --init released --elements paperrand:128 --lr 5e-5 --epochs 6 \
  --out tmp/rt_cache/probe/more > redteam/probe/more.out 2>&1; cp tmp/rt_cache/probe/more/train.log redteam/probe/more.log
python -u redteam/common/train.py --material iso --init scratch --elements paper:32 --pretrain-epochs 3 --epochs 6 \
  --out tmp/rt_cache/probe/less > redteam/probe/less.out 2>&1; cp tmp/rt_cache/probe/less/train.log redteam/probe/less.log
python -u redteam/common/train.py --material ani --init released --elements 53,111,777 --lr 1e-4 --epochs 6 \
  --out tmp/rt_cache/probe/ftest > redteam/probe/ftest.out 2>&1; cp tmp/rt_cache/probe/ftest/train.log redteam/probe/ftest.log
echo JOB1 DONE
