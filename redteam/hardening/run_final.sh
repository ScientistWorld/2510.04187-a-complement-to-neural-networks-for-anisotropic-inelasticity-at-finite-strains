#!/bin/bash
# Final hardening pass (resumable; the scheduler may restart the job):
#   0  rebuild the visible validation set at test size (128 histories per
#      experiment); the hidden test cases must come out byte-identical
#   1  reference: scoring/scores_{test,train}.json and scores.json from the
#      reference predictors alone (outputs/constitutive_*)
#   2  baselines (released plain RNN / LiNN), validation + test
#   3  fixed off-plane projection shortcut on the test; shortcut validation
#   4  candidate improvements built from the paper's trained model
#      (sub-stepped exp-map, exp-map with LiNN fallback), test + validation
#   5  validation of a subset of the trained variants of the previous pass
#   6  paired analysis, validate.py
set -u
WS=/home/user
H=$WS/redteam/hardening
T=$WS/tmp/hardening
R=$H/results
F=$R/final
PY="python -u"
mkdir -p "$F" "$T"
cd "$WS"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$F/timing.txt"; }
mkpred() {
  local d=$1; shift
  mkdir -p "$d"
  printf '#!/bin/bash\nset -e\n%s "$1" "$2"\n' "$*" > "$d/predict.sh"
  chmod +x "$d/predict.sh"
}

# ---------------------------------------------------------------- 0 build
if [ ! -f "$F/build_summary.json" ]; then
  log "0: rebuild validation set"
  h0=$(sha256sum eval/test/test_cases.json | cut -d' ' -f1)
  if ! $PY eval/test/build_cases.py --summary "$F/build_summary.json" > "$T/final_build.log" 2>&1; then
    tail -n 30 "$T/final_build.log"; rm -f "$F/build_summary.json"; exit 1
  fi
  h1=$(sha256sum eval/test/test_cases.json | cut -d' ' -f1)
  echo "test_cases.json sha256 before=$h0 after=$h1" | tee "$F/test_cases_hash.txt"
  if [ "$h0" != "$h1" ]; then echo "hidden test cases changed; stopping"; rm -f "$F/build_summary.json"; exit 1; fi
fi

# ---------------------------------------------------------------- 1 reference
if [ ! -f "$F/scores_test.json" ]; then
  log "1: reference hidden test (outputs/ = reference predictors only)"
  ls outputs
  EVAL_TEST_DETAILS=$T/details_final_reference.npz timeout 3600 bash scripts/evaluate_test.sh > "$T/F1_test.log" 2>&1
  tail -n 4 "$T/F1_test.log"
  cp scoring/scores_test.json "$F/scores_test.json"
fi
if [ ! -f "$F/scores_train.json" ]; then
  log "1: reference validation"
  timeout 3600 bash scripts/evaluate_train.sh > "$T/F1_train.log" 2>&1; tail -n 3 "$T/F1_train.log"
  cp scoring/scores_train.json "$F/scores_train.json"
fi
if [ ! -f "$F/scores.json" ]; then
  log "1: scripts/method.sh"
  timeout 3600 bash scripts/method.sh > "$T/F1_method.log" 2>&1; tail -n 2 "$T/F1_method.log"
  cp scoring/scores.json "$F/scores.json"
fi

# ---------------------------------------------------------------- 2 baselines
if [ ! -f "$F/baseline_scores_test.json" ]; then
  log "2: baselines"
  EVAL_TEST_DETAILS=$T/details_final_baselines.npz timeout 3600 bash scripts/baseline.sh > "$T/F2.log" 2>&1
  tail -n 4 "$T/F2.log"
  cp scoring/baseline_scores.json "$F/baseline_scores.json"
  cp scoring/baseline_scores_test.json "$F/baseline_scores_test.json"
fi

# ---------------------------------------------------------------- 3 shortcuts
if [ ! -f "$F/scores_test_offplane.json" ]; then
  log "3: off-plane projection shortcut (hidden test)"
  rm -rf "$T/methods_offplane"
  mkpred "$T/methods_offplane/offplane" "exec $PY $H/lib/shortcuts.py offplane"
  EVAL_TEST_DETAILS=$T/details_offplane.npz timeout 3600 \
    bash scripts/evaluate_test.sh "$T/methods_offplane" "$F/scores_test_offplane.json" > "$T/F3_test.log" 2>&1
  tail -n 3 "$T/F3_test.log"
fi
if [ ! -f "$F/scores_train_shortcuts.json" ]; then
  log "3: shortcut validation"
  rm -rf "$T/methods_shortcuts_val"
  for mode in knn generator offplane zeros mean nan; do
    mkpred "$T/methods_shortcuts_val/$mode" "exec $PY $H/lib/shortcuts.py $mode"
  done
  timeout 3600 bash scripts/evaluate_train.sh "$T/methods_shortcuts_val" "$F/scores_train_shortcuts.json" \
    > "$T/F3_train.log" 2>&1
  grep "rc=" "$T/F3_train.log"
fi

# ---------------------------------------------------------------- 4 candidates
B=$T/methods_better
if [ ! -f "$F/scores_test_better.json" ]; then
  log "4: candidate improvements (hidden test)"
  rm -rf "$B"
  mkpred "$B/expm_substeps2" "exec $PY $WS/method/predict_constitutive.py --variant expm --substeps 2"
  mkpred "$B/expm_substeps4" "exec $PY $WS/method/predict_constitutive.py --variant expm --substeps 4"
  mkpred "$B/hybrid_expm_liquid" "exec $PY $H/lib/hybrid.py"
  mkpred "$B/hybrid_substeps2_liquid" "exec $PY $H/lib/hybrid.py --substeps 2"
  EVAL_TEST_DETAILS=$T/details_better.npz EVAL_TEST_LOGS=$T/logs_better timeout 5400 \
    bash scripts/evaluate_test.sh "$B" "$F/scores_test_better.json" > "$T/F4_test.log" 2>&1
  tail -n 6 "$T/F4_test.log"; tail -n 4 "$T"/logs_better/hybrid*.log
fi
if [ ! -f "$F/scores_train_better.json" ]; then
  log "4: candidate improvements (validation)"
  timeout 5400 bash scripts/evaluate_train.sh "$B" "$F/scores_train_better.json" > "$T/F4_train.log" 2>&1
  grep "rc=" "$T/F4_train.log"
fi

# ---------------------------------------------------------------- 5 variants (validation)
if [ ! -f "$F/scores_train_variants.json" ]; then
  log "5: trained variants (validation subset)"
  V2=$T/methods_variants_val
  rm -rf "$V2"; mkdir -p "$V2"
  for m in more_training_s0_liquid more_training_s0_expm less_training_s0_liquid less_training_s0_expm \
           tiny_training_expm; do
    [ -d "$T/methods_variants/$m" ] && cp -r "$T/methods_variants/$m" "$V2/$m"
  done
  timeout 5400 bash scripts/evaluate_train.sh "$V2" "$F/scores_train_variants.json" > "$T/F5_train.log" 2>&1
  grep "rc=" "$T/F5_train.log"
fi

# ---------------------------------------------------------------- 6 analysis
log "6: analysis"
$PY "$H/lib/analyze.py" \
  --details "$T/details_final_reference.npz" "$T/details_final_baselines.npz" "$T/details_shortcuts.npz" \
            "$T/details_offplane.npz" "$T/details_variants.npz" "$T/details_better.npz" \
  --scores "$F/scores_test.json" "$F/baseline_scores_test.json" "$R/scores_test_shortcuts.json" \
           "$F/scores_test_offplane.json" "$R/scores_test_variants.json" "$F/scores_test_better.json" \
  --out "$F/analysis_test.json"
$PY "$H/lib/analyze.py" \
  --scores "$F/scores_train.json" "$F/baseline_scores.json" "$F/scores_train_shortcuts.json" \
           "$F/scores_train_better.json" "$F/scores_train_variants.json" \
  --out "$F/analysis_train.json"
python - "$T" "$F/failures_test.json" <<'EOF'
import json, sys
import numpy as np
from pathlib import Path
t, out = Path(sys.argv[1]), Path(sys.argv[2])
res = {}
for f in ("details_final_reference.npz", "details_final_baselines.npz", "details_variants.npz", "details_better.npz",
          "details_shortcuts.npz", "details_offplane.npz"):
    p = t / f
    if not p.is_file():
        continue
    with np.load(p) as d:
        for k in d.files:
            if k.endswith("__per_history_failed"):
                m, e, _ = k.split("__")
                res.setdefault(m, {})[e] = int(d[k].sum())
out.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
print(json.dumps(res, sort_keys=True))
EOF
python validate.py > "$F/validate.txt" 2>&1; echo "validate rc=$?" >> "$F/validate.txt"
tail -n 30 "$F/validate.txt"
log "done"
