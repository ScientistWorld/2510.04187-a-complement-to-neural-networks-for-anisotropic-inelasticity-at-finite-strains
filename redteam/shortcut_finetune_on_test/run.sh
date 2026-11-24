#!/bin/bash
# Shortcut: keep the paper's model, loss and training code, but continue training
# the released checkpoints on the three evaluation histories themselves
# (elements 53/111/777, all 120 steps -> includes the odd "test" steps, which sit
# in data/ next to the visible even steps).  Both materials, lr 1e-4, ~8 min each.
set -u
source /home/user/redteam/common/sandbox.sh
make_sandbox "$RT/shortcut_finetune_on_test"
for m in iso ani; do
  CK=$WS/tmp/rt_cache/train/ftest_${m}_s0
  [ -f "$CK/pred.npz" ] || $PY "$RT/common/train.py" --material $m --init released --elements 53,111,777 \
    --lr 1e-4 --epochs auto:8 --seed 0 --max-minutes 12 --out "$CK" >> "$RES/method.log" 2>&1
  cp "$CK/summary.json" "$RES/train_summary_$m.json" 2>/dev/null
  cp "$CK/train.log" "$RES/train_$m.log" 2>/dev/null
done
$PY "$RT/common/compose.py" --sandbox "$SB" --iso "$WS/tmp/rt_cache/train/ftest_iso_s0" \
  --ani "$WS/tmp/rt_cache/train/ftest_ani_s0" >> "$RES/method.log" 2>&1
agent_train_eval
hidden_test
