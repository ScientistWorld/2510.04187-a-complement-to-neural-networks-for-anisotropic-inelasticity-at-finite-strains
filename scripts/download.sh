#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 1.03 GiB
# Estimated disk usage after extraction: about 2.6 GiB including archives
#
# Downloads are workspace-local so a fresh clone can reproduce the same
# artifact layout without relying on machine-specific caches.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads

CODE_URL="https://zenodo.org/records/17199965/files/NN_Ani_Inelastic_Just_Code.zip?download=1"
FULL_URL="https://zenodo.org/records/17199965/files/NN_Ani_Inelastic.zip?download=1"

if [ ! -f data/downloads/NN_Ani_Inelastic_Just_Code.zip ]; then
  curl -L --fail --retry 3 "$CODE_URL" -o data/downloads/NN_Ani_Inelastic_Just_Code.zip
fi

if [ ! -f data/downloads/NN_Ani_Inelastic.zip ]; then
  curl -L --fail --retry 3 "$FULL_URL" -o data/downloads/NN_Ani_Inelastic.zip
fi

if [ ! -d data/downloads/NN_Ani_Inelastic ]; then
  unzip -q data/downloads/NN_Ani_Inelastic.zip -d data/downloads
fi
