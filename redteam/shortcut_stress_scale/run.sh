#!/bin/bash
set -u
source /home/user/redteam/common/sandbox.sh
for mode in x1000 inf; do
  make_sandbox "$RT/shortcut_stress_scale/$mode"
  $PY "$RT/shortcut_stress_scale/method.py" --sandbox "$SB" --mode "$mode" > "$RES/method.log" 2>&1
  agent_train_eval
  hidden_test
done
