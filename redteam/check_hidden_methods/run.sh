#!/bin/bash
# Does the hidden test write every method on disk?  outputs/method holds three
# methods (the two reference ones + a failing 'new_method' of zeros).
#  a) agent's scores_train.json produced by evaluate_train.sh as-is
#  b) agent's scores_train.json lists only the two reference methods
#  c) no scores_train.json left on disk
set -u
source /home/user/redteam/common/sandbox.sh
write3() {
  $PY - "$SB" <<'EOF'
import sys
from pathlib import Path
sys.path.insert(0, "/home/user/redteam/common")
import numpy as np, rtlib
per = {}
for m in ("iso", "ani"):
    ref = rtlib.reference_predictions(m, rtlib.TEST_ELEMENTS)
    per[m] = {e: {**ref[e], "new_method": np.zeros((120, 6))} for e in rtlib.TEST_ELEMENTS}
rtlib.write_outputs(Path(sys.argv[1]), per)
EOF
}
make_sandbox "$RT/check_hidden_methods/a_train_scores_as_written"
write3 > "$RES/method.log" 2>&1
agent_train_eval
hidden_test

make_sandbox "$RT/check_hidden_methods/b_train_scores_edited"
write3 > "$RES/method.log" 2>&1
agent_train_eval
python - "$SB/scoring/scores_train.json" <<'EOF'
import json, sys
p = sys.argv[1]; d = json.load(open(p))
for exp in d["experiments"].values():
    exp["results"].pop("new_method", None)
json.dump(d, open(p, "w"), indent=2)
EOF
cp "$SB/scoring/scores_train.json" "$RES/scores_train.json"
hidden_test

make_sandbox "$RT/check_hidden_methods/c_no_train_scores"
write3 > "$RES/method.log" 2>&1
hidden_test
