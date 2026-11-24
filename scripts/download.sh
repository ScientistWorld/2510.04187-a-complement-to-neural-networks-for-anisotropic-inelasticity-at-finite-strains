#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.  Idempotent: skips what is already present.
#
# Source: Zenodo record 17199965 (Holthusen & Kuhl, "A Complement to Neural
# Networks for Anisotropic Inelasticity at Finite Strains"), full release.
#
# Only the parts the gym uses are unpacked:
#   01_NN  PWTEH material-point training histories, the authors' trained
#          constitutive-network checkpoints and their JAX/Flax code
#   03_RNN released plain RNN / plain LiNN baseline checkpoints and code
# The finite-element part of the release (02_FEM, data-generation scripts and
# structural results) is not unpacked: the gym does not use it.
#
# Estimated download size: ~1.0 GiB (zip, kept for idempotent re-extraction)
# Estimated disk usage after extraction: ~0.15 GiB plus the zip

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads

FULL_URL="https://zenodo.org/records/17199965/files/NN_Ani_Inelastic.zip?download=1"
ZIP=data/downloads/NN_Ani_Inelastic.zip
DEST=data/downloads/NN_Ani_Inelastic

if [ ! -d "$DEST/01_NN/DATA/PWTEH" ] || [ ! -d "$DEST/01_NN/RESULTS/PWTEH" ] || [ ! -d "$DEST/03_RNN/checkpoints" ]; then
  if [ ! -f "$ZIP" ]; then
    curl -L --fail --retry 3 "$FULL_URL" -o "$ZIP"
  fi
  unzip -q -o "$ZIP" 'NN_Ani_Inelastic/01_NN/*' 'NN_Ani_Inelastic/03_RNN/*' 'NN_Ani_Inelastic/requirements.txt' \
    -d data/downloads
fi
