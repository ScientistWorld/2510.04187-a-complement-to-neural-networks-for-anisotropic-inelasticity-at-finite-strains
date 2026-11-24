#!/bin/bash
# Final hardening job: validation set at test size, final reference scores,
# baselines, remaining shortcut checks, candidate improvements, analysis
# (redteam/hardening/run_final.sh; resumable).
set -u
cd /home/user
if [ ! -d data/downloads/NN_Ani_Inelastic/01_NN ]; then
  unzip -q -o data/downloads/NN_Ani_Inelastic.zip 'NN_Ani_Inelastic/01_NN/*' 'NN_Ani_Inelastic/03_RNN/*' \
    -d data/downloads || exit 1
fi
bash redteam/hardening/run_final.sh
