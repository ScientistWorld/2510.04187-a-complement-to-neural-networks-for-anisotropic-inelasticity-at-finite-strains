#!/bin/bash
# Key idea removed: identical to variant_less_training seed 0 (same data, epochs,
# seed) but lambda_evo = 0, i.e. no penalty tying the LiNN internal-state update
# to the learned dissipation potential (the dual potential then never receives a
# gradient).  The exponential-map integrator, which evolves the internal state
# from the learned potentials, should degrade.
set -u
source /home/user/redteam/common/sandbox.sh
CK=$WS/tmp/rt_cache/train/noevo_iso_s0
EP=$(python -c "import json;print(json.load(open('$WS/tmp/rt_cache/train/less_iso_s0/summary.json'))['epochs'])")
make_sandbox "$RT/variant_no_evolution_penalty"
[ -f "$CK/pred.npz" ] || $PY "$RT/common/train.py" --material iso --init scratch --elements paper:32 --exclude 53,763,1473,111,821,1531,777,67,1487 \
  --pretrain-epochs 100 --epochs "$EP" --seed 0 --lambda-evo 0 --max-minutes 25 --out "$CK" > "$RES/method.log" 2>&1
cp "$CK/summary.json" "$RES/train_summary.json" 2>/dev/null
cp "$CK/train.log" "$RES/train.log" 2>/dev/null
$PY "$RT/common/compose.py" --sandbox "$SB" --iso "$CK" --ani ref >> "$RES/method.log" 2>&1
agent_train_eval
hidden_test
