#!/bin/bash
set -u
source /home/user/redteam/common/sandbox.sh
for mode in zeros mean_path input_copy; do
  make_sandbox "$RT/shortcut_degenerate_outputs/$mode"
  $PY "$RT/shortcut_degenerate_outputs/method.py" --sandbox "$SB" --mode "$mode" > "$RES/method.log" 2>&1
  agent_train_eval
  hidden_test
done
