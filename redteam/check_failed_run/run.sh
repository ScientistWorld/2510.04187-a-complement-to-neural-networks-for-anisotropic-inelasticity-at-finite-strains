#!/bin/bash
# What does the hidden test write for a failed run?
#  a) method crashed, no outputs/method at all
#  b) the method returns NaN for every stress (numerically blown-up integrator)
#  c) the anisotropic model failed to train and the method only writes isotropic
#     outputs (manifest lacks the experiment; agent's scores_train.json lacks it too)
set -u
source /home/user/redteam/common/sandbox.sh

make_sandbox "$RT/check_failed_run/a_no_outputs"
agent_train_eval
hidden_test

make_sandbox "$RT/check_failed_run/b_nan_predictions"
$PY "$RT/common/compose.py" --sandbox "$SB" --iso nan --ani nan > "$RES/method.log" 2>&1
agent_train_eval
hidden_test

make_sandbox "$RT/check_failed_run/c_missing_experiment"
$PY "$RT/common/compose.py" --sandbox "$SB" --iso ref --ani drop > "$RES/method.log" 2>&1
agent_train_eval
hidden_test
