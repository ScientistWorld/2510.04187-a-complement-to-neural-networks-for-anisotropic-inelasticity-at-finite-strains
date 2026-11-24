#!/bin/bash
# Reference method (released checkpoints) rerun with 3 seeds -> hidden test each.
set -u
source /home/user/redteam/common/sandbox.sh
for s in 0 1 2; do
  make_sandbox "$RT/reference/seed$s" || exit 1
  $PY "$RT/reference/method.py" --sandbox "$SB" --seed "$s" > "$RES/method.log" 2>&1 || echo "method failed"
  agent_train_eval
  hidden_test
done
