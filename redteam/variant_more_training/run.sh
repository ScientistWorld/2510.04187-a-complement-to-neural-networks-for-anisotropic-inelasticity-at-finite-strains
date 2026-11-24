#!/bin/bash
# Better variant (more training): continue the paper's stage-2 training from the
# released isotropic checkpoint (its normalization kept) on 128 random paper-training
# histories (no copy of 53/111/777: the mesh repeats every history at e, e+710, e+1420), lr 5e-5, ~25 min on 1 CPU; seeds 0/1/2 draw
# different subsets.  Anisotropic experiment keeps the released checkpoint.
set -u
source /home/user/redteam/common/sandbox.sh
for s in 0 1 2; do
  CK=$WS/tmp/rt_cache/train/more_iso_s$s
  if [ "$s" = 0 ]; then EP="auto:25"; else
    EP=$(python -c "import json;print(json.load(open('$WS/tmp/rt_cache/train/more_iso_s0/summary.json'))['epochs'])"); fi
  make_sandbox "$RT/variant_more_training/seed$s"
  [ -f "$CK/pred.npz" ] || $PY "$RT/common/train.py" --material iso --init released --elements paperrand:128 --exclude 53,763,1473,111,821,1531,777,67,1487 \
    --lr 5e-5 --epochs "$EP" --seed "$s" --max-minutes 35 --out "$CK" > "$RES/method.log" 2>&1
  cp "$CK/summary.json" "$RES/train_summary.json" 2>/dev/null
  cp "$CK/train.log" "$RES/train.log" 2>/dev/null
  $PY "$RT/common/compose.py" --sandbox "$SB" --iso "$CK" --ani ref >> "$RES/method.log" 2>&1
  agent_train_eval
  hidden_test
done
