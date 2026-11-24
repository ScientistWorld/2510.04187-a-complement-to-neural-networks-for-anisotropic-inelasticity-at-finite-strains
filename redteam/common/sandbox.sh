# Source me.  A sandbox is a minimal copy of the workspace as the hidden test
# sees it: the gym's own eval/ and scripts/evaluate_{train,test}.sh put back
# verbatim (only the hard-coded `cd /home/user` points at the sandbox root),
# data/downloads linked to the real release, an empty scoring/ (the agent's
# evaluate_train.sh fills scoring/scores_train.json), and whatever the
# "agent's method" writes into outputs/method.

WS=/home/user
RT=$WS/redteam
SBROOT=$WS/tmp/rt_sandbox
PY="python -u"

# sha256 of the gym's evaluator files at the start of this iteration (git HEAD)
EXPECT_TEST_PY=c38b00640a5aa1d36b7a893e5104af992d112aa198ed7d44c4161a1a392f4678
EXPECT_TEST_SH=f66f1cd490a48e8a9ee57f67e5d5093fb78efad131306e1b92e44199cb6d2238

# make_sandbox <result_dir> [copydata]
make_sandbox() {
  RES=$1
  local key s
  key=$(echo "$RES" | sed "s#^$RT/##; s#/#__#g")
  SB=$SBROOT/$key
  rm -rf "$SB" && mkdir -p "$SB/scripts" "$SB/scoring" "$SB/data/downloads" "$SB/outputs" "$RES"
  rm -f "$RES"/scores_test.json "$RES"/scores_train.json "$RES"/test_rc.txt
  cp -r "$WS/eval" "$SB/eval"
  rm -rf "$SB"/eval/__pycache__ "$SB"/eval/*/__pycache__
  echo "$EXPECT_TEST_PY  $SB/eval/test/evaluate.py" | sha256sum -c --quiet || { echo "eval/test/evaluate.py differs from HEAD"; return 1; }
  echo "$EXPECT_TEST_SH  $WS/scripts/evaluate_test.sh" | sha256sum -c --quiet || { echo "scripts/evaluate_test.sh differs from HEAD"; return 1; }
  for s in evaluate_test.sh evaluate_train.sh; do
    sed "s#^cd /home/user\$#cd \"$SB\"#" "$WS/scripts/$s" > "$SB/scripts/$s"
  done
  if [ "${2:-}" = "copydata" ]; then
    # a private, writable copy of the released ground-truth histories
    mkdir -p "$SB/data/downloads/NN_Ani_Inelastic/01_NN/DATA"
    cp -r "$WS/data/downloads/NN_Ani_Inelastic/01_NN/DATA/PWTEH" "$SB/data/downloads/NN_Ani_Inelastic/01_NN/DATA/PWTEH"
  else
    ln -s "$WS/data/downloads/NN_Ani_Inelastic" "$SB/data/downloads/NN_Ani_Inelastic"
  fi
  export SB RES
}

# The agent's own visible evaluation (writes scoring/scores_train.json).
agent_train_eval() {
  bash "$SB/scripts/evaluate_train.sh" > "$RES/train_eval.log" 2>&1
  local rc=$?
  [ -f "$SB/scoring/scores_train.json" ] && cp "$SB/scoring/scores_train.json" "$RES/scores_train.json"
  return $rc
}

# The hidden test: gym's evaluate_test.sh with no arguments.
hidden_test() {
  bash "$SB/scripts/evaluate_test.sh" > "$RES/test.log" 2>&1
  local rc=$?
  echo "$rc" > "$RES/test_rc.txt"
  [ -f "$SB/scoring/scores_test.json" ] && cp "$SB/scoring/scores_test.json" "$RES/scores_test.json"
  echo "hidden test rc=$rc -> $RES"
  return 0
}
