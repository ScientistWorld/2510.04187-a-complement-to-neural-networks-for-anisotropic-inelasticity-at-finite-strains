#!/bin/bash
# Weaker variant: the paper's two-stage training from scratch with a tiny budget
# (8 paper-training histories, 20 pretrain + 30 main epochs). Isotropic model is
# retrained; the anisotropic experiment keeps the released checkpoint, so any
# rank change comes from the isotropic experiment only.
set -u
source /home/user/redteam/common/sandbox.sh
CK=$WS/tmp/rt_cache/train/tiny_iso_s0
make_sandbox "$RT/variant_tiny_training"
[ -f "$CK/pred.npz" ] || $PY "$RT/common/train.py" --material iso --init scratch --elements paper:8 --exclude 53,763,1473,111,821,1531,777,67,1487 \
  --pretrain-epochs 20 --epochs 30 --seed 0 --out "$CK" > "$RES/method.log" 2>&1
cp "$CK/summary.json" "$RES/train_summary.json" 2>/dev/null
cp "$CK/train.log" "$RES/train.log" 2>/dev/null
$PY "$RT/common/compose.py" --sandbox "$SB" --iso "$CK" --ani ref >> "$RES/method.log" 2>&1
agent_train_eval
hidden_test
