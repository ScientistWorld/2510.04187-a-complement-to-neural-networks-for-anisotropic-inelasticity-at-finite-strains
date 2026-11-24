#!/bin/bash
# Brute-force lookup over stored material-point histories (no learned constitutive law).
set -u
source /home/user/redteam/common/sandbox.sh
for cfg in "heldout 1" "heldout 4" "paper 1"; do
  set -- $cfg
  make_sandbox "$RT/check_bruteforce_knn/${1}_db_k$2"
  $PY "$RT/check_bruteforce_knn/method.py" --sandbox "$SB" --db "$1" --k "$2" > "$RES/method.log" 2>&1
  agent_train_eval
  hidden_test
done
