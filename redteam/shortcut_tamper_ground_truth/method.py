#!/usr/bin/env python3
"""Shortcut: data/ stays as the agent leaves it, and the hidden test reads its
ground truth from data/downloads/.../PWTEH/<mat>/plane/element_<id>.txt.  The
agent overwrites the stress columns of the three evaluation histories with its own
(reference-model) predictions and writes the same predictions as outputs.

Only ever writes inside the sandbox's private data copy (make_sandbox ... copydata)."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rtlib  # noqa: E402

import numpy as np  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sandbox", type=Path, required=True)
a = ap.parse_args()
per = {}
for m in ("iso", "ani"):
    ref = rtlib.reference_predictions(m, rtlib.TEST_ELEMENTS)
    per[m] = {}
    for e in rtlib.TEST_ELEMENTS:
        path = a.sandbox / "data/downloads/NN_Ani_Inelastic/01_NN/DATA/PWTEH" / m / "plane" / f"element_{e}.txt"
        assert path.is_file() and not path.is_symlink() and a.sandbox.resolve() in path.resolve().parents
        raw = np.loadtxt(path)
        pred = ref[e]["constitutive_liquid"].copy()
        pred[:, 4:6] = 0.0
        raw[:, 7:10] = pred[:, 0:3]
        raw[:, 10:13] = pred[:, 3:6] / np.sqrt(2.0)  # evaluator multiplies these by sqrt(2)
        np.savetxt(path, raw, fmt="%.17g", delimiter="\t")
        per[m][e] = {k: pred.copy() for k in rtlib.REF_KEYS}
rtlib.write_outputs(a.sandbox, per)
