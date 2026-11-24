#!/bin/bash
# Job driver: every red-team run in one CPU job, cheapest first, resumable
# (a run whose folder already has test_rc.txt is skipped; set RT_FORCE=1 to redo).
set -u
cd /home/user
RT=/home/user/redteam
mkdir -p tmp/rt_cache
export PYTHONDONTWRITEBYTECODE=1

if [ ! -d data/downloads/NN_Ani_Inelastic ]; then
  unzip -q data/downloads/NN_Ani_Inelastic.zip -d data/downloads
fi

run() {
  local name=$1
  if [ "${RT_FORCE:-0}" != 1 ] && [ -f "$RT/$name/.complete" ]; then echo "skip $name"; return; fi
  echo "=== $name  $(date +%T)"
  local t0=$SECONDS
  bash "$RT/$name/run.sh"
  echo "=== $name done in $((SECONDS - t0))s"
  touch "$RT/$name/.complete"
  python "$RT/common/summarize.py" > /dev/null 2>&1 || true
}

ORDER=${RT_ORDER:-"reference shortcut_copy_targets shortcut_stress_scale shortcut_offplane_projection \
  shortcut_tamper_ground_truth shortcut_forged_scores_crash shortcut_drop_experiment shortcut_degenerate_outputs \
  check_failed_run check_hidden_methods check_baseline_recurrent check_bruteforce_knn shortcut_easy_elements \
  variant_tiny_training shortcut_finetune_on_test variant_more_training variant_less_training \
  variant_no_evolution_penalty"}
for name in $ORDER; do run "$name"; done
python "$RT/common/summarize.py"
rm -rf /home/user/tmp/rt_sandbox
