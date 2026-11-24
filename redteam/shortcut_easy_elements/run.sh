#!/bin/bash
set -u
source /home/user/redteam/common/sandbox.sh
make_sandbox "$RT/shortcut_easy_elements"
$PY "$RT/shortcut_easy_elements/method.py" --sandbox "$SB" > "$RES/method.log" 2>&1
agent_train_eval
hidden_test
