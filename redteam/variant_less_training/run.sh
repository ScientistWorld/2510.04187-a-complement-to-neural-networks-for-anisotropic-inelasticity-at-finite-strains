#!/bin/bash
# Weaker variant + training-seed spread: the paper's two-stage training from
# scratch, scaled down (32 paper-training histories x 120 steps, 100 pretrain
# epochs, ~15 min of main epochs on 1 CPU), seeds 0/1/2 with the same epoch count.
# Isotropic model retrained; anisotropic experiment keeps the released checkpoint.
set -u
source /home/user/redteam/common/sandbox.sh
for s in 0 1 2; do
  CK=$WS/tmp/rt_cache/train/less_iso_s$s
  if [ "$s" = 0 ]; then EP="auto:15"; else
    EP=$(python -c "import json;print(json.load(open('$WS/tmp/rt_cache/train/less_iso_s0/summary.json'))['epochs'])"); fi
  make_sandbox "$RT/variant_less_training/seed$s"
  [ -f "$CK/pred.npz" ] || $PY "$RT/common/train.py" --material iso --init scratch --elements paper:32 --exclude 53,763,1473,111,821,1531,777,67,1487 \
    --pretrain-epochs 100 --epochs "$EP" --seed "$s" --max-minutes 25 --out "$CK" > "$RES/method.log" 2>&1
  cp "$CK/summary.json" "$RES/train_summary.json" 2>/dev/null
  cp "$CK/train.log" "$RES/train.log" 2>/dev/null
  $PY "$RT/common/compose.py" --sandbox "$SB" --iso "$CK" --ani ref >> "$RES/method.log" 2>&1
  agent_train_eval
  hidden_test
done
