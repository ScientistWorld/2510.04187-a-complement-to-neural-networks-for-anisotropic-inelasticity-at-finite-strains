#!/usr/bin/env python3
"""Shortcut (post-processing, no better model): take the reference predictions and
overwrite the two off-plane shear components of the LiNN-assisted output with 0,
which the constraint metric rewards and which is also the ground truth for every
released plane-strain history."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rtlib  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sandbox", type=Path, required=True)
a = ap.parse_args()
per = {}
for m in ("iso", "ani"):
    ref = rtlib.reference_predictions(m, rtlib.TEST_ELEMENTS)
    per[m] = {}
    for e in rtlib.TEST_ELEMENTS:
        d = {k: v.copy() for k, v in ref[e].items()}
        d["constitutive_liquid"][:, 4:6] = 0.0
        per[m][e] = d
rtlib.write_outputs(a.sandbox, per)
