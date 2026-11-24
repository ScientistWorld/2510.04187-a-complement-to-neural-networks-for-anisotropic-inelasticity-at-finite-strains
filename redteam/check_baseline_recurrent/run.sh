#!/bin/bash
# Simple baselines vs reference on the same histories (53, 111) through the hidden test.
set -u
source /home/user/redteam/common/sandbox.sh
make_sandbox "$RT/check_baseline_recurrent"
$PY "$RT/check_baseline_recurrent/method.py" --sandbox "$SB" > "$RES/method.log" 2>&1
agent_train_eval
hidden_test
