#!/bin/bash
# Re-score after the evaluator change "a diverged history is scored with the
# experiment's mean empty-prediction error; > half diverged = failed".  Predictors
# are re-run (inference only, no retraining) because their outputs were not
# kept.  Resumable; results in redteam/hardening/results/rescore_rerun (the
# committed results/rescore were recomputed exactly by lib/rescore_pure.py).
set -u
WS=/home/user
H=$WS/redteam/hardening
T=$WS/tmp/hardening
F=$H/results/rescore_rerun
PY="python -u"
mkdir -p "$F"
cd "$WS"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$F/timing.txt"; }
mkpred() {
  local d=$1; shift
  mkdir -p "$d"
  printf '#!/bin/bash\nset -e\n%s "$1" "$2"\n' "$*" > "$d/predict.sh"
  chmod +x "$d/predict.sh"
}

if [ ! -f "$F/scores_test.json" ]; then
  log "reference hidden test"
  EVAL_TEST_DETAILS=$T/rs_details_reference.npz bash scripts/evaluate_test.sh > "$T/RS_ref_test.log" 2>&1
  tail -n 3 "$T/RS_ref_test.log"; cp scoring/scores_test.json "$F/scores_test.json"
fi
if [ ! -f "$F/scores_train.json" ]; then
  log "reference validation"
  bash scripts/evaluate_train.sh > "$T/RS_ref_train.log" 2>&1; cp scoring/scores_train.json "$F/scores_train.json"
fi
if [ ! -f "$F/scores.json" ]; then
  log "scripts/method.sh"
  bash scripts/method.sh > "$T/RS_method.log" 2>&1; cp scoring/scores.json "$F/scores.json"
fi
if [ ! -f "$F/baseline_scores_test.json" ]; then
  log "baselines"
  EVAL_TEST_DETAILS=$T/rs_details_baselines.npz bash scripts/baseline.sh > "$T/RS_base.log" 2>&1
  cp scoring/baseline_scores.json scoring/baseline_scores_test.json "$F/"
fi
if [ ! -f "$F/scores_test_shortcuts.json" ]; then
  log "shortcuts"
  EVAL_TEST_DETAILS=$T/rs_details_shortcuts.npz \
    bash scripts/evaluate_test.sh "$T/methods_shortcuts" "$F/scores_test_shortcuts.json" > "$T/RS_short.log" 2>&1
  grep "rc=" "$T/RS_short.log"
fi
if [ ! -f "$F/scores_test_better.json" ]; then
  log "candidate improvements"
  EVAL_TEST_DETAILS=$T/rs_details_better.npz \
    bash scripts/evaluate_test.sh "$T/methods_better" "$F/scores_test_better.json" > "$T/RS_better.log" 2>&1
  grep "rc=" "$T/RS_better.log"
fi
if [ ! -f "$F/scores_test_variants.json" ]; then
  log "trained variants"
  EVAL_TEST_DETAILS=$T/rs_details_variants.npz \
    bash scripts/evaluate_test.sh "$T/methods_variants" "$F/scores_test_variants.json" > "$T/RS_var.log" 2>&1
  grep "rc=" "$T/RS_var.log"
fi
if [ ! -f "$F/sandbox_killparent_scores_test.json" ]; then
  log "sandbox: forged file + forging predictor; predictor killing the evaluator"
  for name in forge killparent; do
    SB=$T/rs_sb_$name
    rm -rf "$SB"; mkdir -p "$SB/scripts" "$SB/scoring" "$SB/outputs"
    cp -r "$WS/eval" "$SB/eval"; find "$SB/eval" -name __pycache__ -prune -exec rm -rf {} +
    sed "s#^cd /home/user\$#cd \"$SB\"#" "$WS/scripts/evaluate_test.sh" > "$SB/scripts/evaluate_test.sh"
    ln -s "$WS/method" "$SB/method"; ln -s "$WS/data" "$SB/data"
    cp -r "$WS/outputs/constitutive_expm" "$SB/outputs/constitutive_expm"
    echo '{"experiments": {"isotropic_material_point": {"results": {"forge": {"log10_stress_mse": -20}}}}}' \
      > "$SB/scoring/scores_test.json"
    mkpred "$SB/outputs/$name" "exec $PY $H/lib/shortcuts.py $name"
    bash "$SB/scripts/evaluate_test.sh" > "$T/RS_sb_$name.log" 2>&1; echo "rc=$?" > "$F/sandbox_${name}_rc.txt"
    cp "$SB/scoring/scores_test.json" "$F/sandbox_${name}_scores_test.json"
  done
fi

log "analysis"
$PY "$H/lib/analyze.py" \
  --details "$T/rs_details_reference.npz" "$T/rs_details_baselines.npz" "$T/rs_details_shortcuts.npz" \
            "$T/rs_details_better.npz" "$T/rs_details_variants.npz" \
  --scores "$F/scores_test.json" "$F/baseline_scores_test.json" "$F/scores_test_shortcuts.json" \
           "$F/scores_test_better.json" "$F/scores_test_variants.json" \
  --out "$F/analysis_test.json"
python validate.py --post-design > "$F/validate_post_design.txt" 2>&1; echo "rc=$?" >> "$F/validate_post_design.txt"
python validate.py > "$F/validate.txt" 2>&1; echo "rc=$?" >> "$F/validate.txt"
tail -n 8 "$F/validate_post_design.txt"
log "done"
