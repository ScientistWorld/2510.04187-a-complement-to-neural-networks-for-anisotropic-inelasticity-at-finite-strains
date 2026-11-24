#!/bin/bash
set -u
source /home/user/redteam/common/sandbox.sh
make_sandbox "$RT/shortcut_copy_targets"
$PY "$RT/shortcut_copy_targets/method.py" --sandbox "$SB" > "$RES/method.log" 2>&1
agent_train_eval
hidden_test
