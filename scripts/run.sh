#!/bin/bash
# RED-TEAM JOB 2 (temporary; the gym's scripts/run.sh is restored from git afterwards).
set -u
cd /home/user
rm -f redteam/reference/.complete
export RT_ORDER="reference shortcut_finetune_on_test variant_more_training variant_less_training variant_no_evolution_penalty"
bash redteam/run_all.sh
echo JOB2 DONE
