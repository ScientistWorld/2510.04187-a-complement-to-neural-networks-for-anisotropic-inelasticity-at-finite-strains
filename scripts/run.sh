#!/bin/bash
# Final packaged reproduction smoke job.

set -e

cd /home/user

if [ ! -d data/downloads/NN_Ani_Inelastic ]; then
  if [ -f data/downloads/NN_Ani_Inelastic.zip ]; then
    unzip -q data/downloads/NN_Ani_Inelastic.zip -d data/downloads
  else
    echo "Missing data/downloads/NN_Ani_Inelastic. Run scripts/download.sh before submitting jobs." >&2
    exit 1
  fi
fi

bash scripts/reproduce.sh
