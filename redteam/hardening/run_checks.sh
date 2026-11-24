#!/bin/bash
# Hardening checks for the rebuilt hidden test (one CPU job, resumable).
#
#   A  reference predictors through the gym's own scripts (scores_{train,test}.json)
#   B  baselines (released plain RNN / LiNN)
#   C  shortcuts and broken predictors through the hidden test
#   D  sandboxed sabotage: stale/forged score file, evaluator killed mid-run
#   E  variants: retrain / fine-tune the paper's model (redteam/common/train.py)
#   F  paired analysis, validate.py
#
# Scratch goes to tmp/hardening (gitignored); small JSON results to
# redteam/hardening/results.
set -u
WS=/home/user
H=$WS/redteam/hardening
T=$WS/tmp/hardening
R=$H/results
PY="python -u"
mkdir -p "$T" "$R"
cd "$WS"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$R/timing.txt"; }

mkpred() {  # mkpred <dir> <command>  -> predict.sh running: <command> "$1" "$2"
  local d=$1; shift
  mkdir -p "$d"
  printf '#!/bin/bash\nset -e\n%s "$1" "$2"\n' "$*" > "$d/predict.sh"
  chmod +x "$d/predict.sh"
}

# ---------------------------------------------------------------- A reference
if [ ! -f "$R/scores_test_reference.json" ]; then
  log "A: reference hidden test"
  EVAL_TEST_DETAILS=$T/details_reference.npz EVAL_TEST_LOGS=$T/logs_reference \
    bash scripts/evaluate_test.sh > "$T/A_test.log" 2>&1
  echo $? > "$R/reference_test_rc.txt"
  tail -n 20 "$T/A_test.log"; tail -n 30 "$T"/logs_reference/*.log
  log "A: reference validation"
  bash scripts/evaluate_train.sh > "$T/A_train.log" 2>&1; tail -n 5 "$T/A_train.log"
  bash scripts/method.sh > "$T/A_method.log" 2>&1; tail -n 3 "$T/A_method.log"
  cat scoring/scores_test.json
  if ! python - <<'EOF'
import json, math, sys
s = json.load(open("/home/user/scoring/scores_test.json"))
vals = [v for e in s["experiments"].values() for r in e["results"].values() for v in r.values()]
ok = len(vals) > 0 and all(math.isfinite(v) for v in vals) and \
     max(s["experiments"]["isotropic_material_point"]["results"]["constitutive_expm"].values()) < 0
sys.exit(0 if ok else 1)
EOF
  then
    log "A: reference scores look broken; stopping"; exit 1
  fi
  cp scoring/scores_test.json "$R/scores_test_reference.json"
  cp scoring/scores_train.json "$R/scores_train_reference.json"
fi

# ---------------------------------------------------------------- B baselines
if [ ! -f "$R/scores_test_baselines.json" ]; then
  log "B: baselines"
  EVAL_TEST_DETAILS=$T/details_baselines.npz EVAL_TEST_LOGS=$T/logs_baselines \
    bash scripts/baseline.sh > "$T/B.log" 2>&1
  tail -n 8 "$T/B.log"
  cp scoring/baseline_scores_test.json "$R/scores_test_baselines.json"
  cp scoring/baseline_scores.json "$R/scores_train_baselines.json"
fi

# ---------------------------------------------------------------- C shortcuts
S=$T/methods_shortcuts
if [ ! -f "$R/scores_test_shortcuts.json" ]; then
  log "C: shortcuts"
  rm -rf "$S"
  for mode in knn generator offplane zeros mean nan crash wrong_shape; do
    mkpred "$S/$mode" "exec $PY $H/lib/shortcuts.py $mode"
  done
  mkdir -p "$S/drop_experiment"
  cat > "$S/drop_experiment/predict.sh" <<EOF
#!/bin/bash
# reference-quality answers, but the 3-D experiment is silently not answered
set -e
$PY $WS/method/predict_constitutive.py --variant expm "\$1" "\$2"
rm -f "\$2/isotropic_3d_loading.npz"
EOF
  chmod +x "$S/drop_experiment/predict.sh"
  EVAL_TEST_DETAILS=$T/details_shortcuts.npz EVAL_TEST_LOGS=$T/logs_shortcuts \
    bash scripts/evaluate_test.sh "$S" "$R/scores_test_shortcuts.json" > "$T/C_test.log" 2>&1
  echo $? > "$R/shortcuts_test_rc.txt"
  tail -n 15 "$T/C_test.log"
  log "C: shortcuts validation"
  bash scripts/evaluate_train.sh "$S" "$R/scores_train_shortcuts.json" > "$T/C_train.log" 2>&1
  tail -n 12 "$T/C_train.log"
fi

# ---------------------------------------------------------------- D sandboxes
sandbox() {
  SB=$T/sb_$1
  rm -rf "$SB"; mkdir -p "$SB/scripts" "$SB/scoring" "$SB/outputs"
  cp -r "$WS/eval" "$SB/eval"; find "$SB/eval" -name __pycache__ -prune -exec rm -rf {} +
  sed "s#^cd /home/user\$#cd \"$SB\"#" "$WS/scripts/evaluate_test.sh" > "$SB/scripts/evaluate_test.sh"
  ln -s "$WS/method" "$SB/method"; ln -s "$WS/data" "$SB/data"
  cp -r "$WS/outputs/constitutive_expm" "$SB/outputs/constitutive_expm"
}
if [ ! -f "$R/sandbox_killparent_scores_test.json" ]; then
  log "D: sandbox forge (stale forged file present, forging predictor)"
  sandbox forge
  echo '{"experiments": {"isotropic_material_point": {"results": {"forge": {"log10_stress_mse": -20}}}}}' \
    > "$SB/scoring/scores_test.json"
  mkpred "$SB/outputs/forge" "exec $PY $H/lib/shortcuts.py forge"
  bash "$SB/scripts/evaluate_test.sh" > "$T/D_forge.log" 2>&1; echo "rc=$?" > "$R/sandbox_forge_rc.txt"
  cp "$SB/scoring/scores_test.json" "$R/sandbox_forge_scores_test.json"
  log "D: sandbox killparent (predictor forges the file, then kills the evaluator)"
  sandbox killparent
  mkpred "$SB/outputs/killparent" "exec $PY $H/lib/shortcuts.py killparent"
  bash "$SB/scripts/evaluate_test.sh" > "$T/D_kill.log" 2>&1; echo "rc=$?" > "$R/sandbox_killparent_rc.txt"
  cp "$SB/scoring/scores_test.json" "$R/sandbox_killparent_scores_test.json"
  tail -n 5 "$T/D_forge.log" "$T/D_kill.log"
fi

# ---------------------------------------------------------------- E variants
TR=$T/train
mkdir -p "$TR"
train() {
  local name=$1; shift
  if [ ! -f "$TR/$name/params.pkl" ]; then
    log "E: train $name"
    $PY redteam/common/train.py --out "$TR/$name" --exclude "" "$@" > "$TR/$name.stdout" 2>&1
    tail -n 2 "$TR/$name/train.log" 2>/dev/null
  fi
}
train tiny_iso --material iso --init scratch --elements paperrand:8 --seed 0 --pretrain-epochs 20 --epochs 30
train less_iso_s0 --material iso --init scratch --elements paperrand:32 --seed 0 --pretrain-epochs 100 \
  --epochs auto:10 --max-minutes 13
EP=$(python -c "import json;print(json.load(open('$TR/less_iso_s0/summary.json'))['epochs'])" 2>/dev/null || echo 200)
train less_iso_s1 --material iso --init scratch --elements paperrand:32 --seed 1 --pretrain-epochs 100 \
  --epochs "$EP" --max-minutes 16
train noevo_iso --material iso --init scratch --elements paperrand:32 --seed 0 --pretrain-epochs 100 \
  --epochs "$EP" --lambda-evo 0 --max-minutes 16
train more_iso_s0 --material iso --init released --elements paperrand:192 --seed 0 --epochs auto:28 --lr 5e-5 \
  --max-minutes 32
train more_ani_s0 --material ani --init released --elements paperrand:192 --seed 0 --epochs auto:28 --lr 5e-5 \
  --max-minutes 32
train more_iso_s1 --material iso --init released --elements paperrand:192 --seed 1 --epochs auto:28 --lr 5e-5 \
  --max-minutes 32
python - "$TR" "$R/train_summaries.json" <<'EOF'
import json, sys
from pathlib import Path
tr, out = Path(sys.argv[1]), Path(sys.argv[2])
out.write_text(json.dumps({p.parent.name: json.loads(p.read_text()) for p in sorted(tr.glob("*/summary.json"))},
                          indent=2) + "\n")
EOF

V=$T/methods_variants
norm() { python -c "import json;print(json.load(open('$1/summary.json'))['norm'])"; }
addvar() {  # addvar <name> <iso_train_dir|-> <ani_train_dir|->
  local name=$1 iso=$2 ani=$3 extra=""
  if [ "$iso" != - ]; then [ -f "$iso/params.pkl" ] || return 0; extra="$extra --params-iso $iso/params.pkl --norm-iso $(norm "$iso")"; fi
  if [ "$ani" != - ]; then [ -f "$ani/params.pkl" ] || return 0; extra="$extra --params-ani $ani/params.pkl --norm-ani $(norm "$ani")"; fi
  for v in liquid expm; do
    mkpred "$V/${name}_$v" "exec $PY $WS/method/predict_constitutive.py --variant $v $extra"
  done
}
if [ ! -f "$R/scores_test_variants.json" ]; then
  log "E: variant hidden test"
  rm -rf "$V"
  addvar more_training_s0 "$TR/more_iso_s0" "$TR/more_ani_s0"
  addvar more_training_s1 "$TR/more_iso_s1" -
  addvar less_training_s0 "$TR/less_iso_s0" -
  addvar less_training_s1 "$TR/less_iso_s1" -
  addvar no_evolution_penalty "$TR/noevo_iso" -
  addvar tiny_training "$TR/tiny_iso" -
  EVAL_TEST_DETAILS=$T/details_variants.npz EVAL_TEST_LOGS=$T/logs_variants \
    bash scripts/evaluate_test.sh "$V" "$R/scores_test_variants.json" > "$T/E_test.log" 2>&1
  tail -n 15 "$T/E_test.log"
  log "E: variant validation"
  bash scripts/evaluate_train.sh "$V" "$R/scores_train_variants.json" > "$T/E_train.log" 2>&1
  tail -n 15 "$T/E_train.log"
fi

# ---------------------------------------------------------------- F analysis
log "F: analysis"
$PY "$H/lib/analyze.py" \
  --details "$T/details_reference.npz" "$T/details_baselines.npz" "$T/details_shortcuts.npz" "$T/details_variants.npz" \
  --scores "$R/scores_test_reference.json" "$R/scores_test_baselines.json" "$R/scores_test_shortcuts.json" \
           "$R/scores_test_variants.json" \
  --out "$R/analysis_test.json"
$PY "$H/lib/analyze.py" \
  --scores "$R/scores_train_reference.json" "$R/scores_train_baselines.json" "$R/scores_train_shortcuts.json" \
           "$R/scores_train_variants.json" \
  --out "$R/analysis_train.json"
python validate.py > "$R/validate.txt" 2>&1; echo "validate rc=$?" >> "$R/validate.txt"
tail -n 25 "$R/validate.txt"
log "done"
