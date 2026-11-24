#!/usr/bin/env python3
"""Degenerate outputs for both method keys:
  zeros       constant zero stress
  mean_path   the mean stress path over the paper's training histories (same for every element)
  input_copy  the strain-input components copied into the stress columns
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rtlib  # noqa: E402

import numpy as np  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sandbox", type=Path, required=True)
ap.add_argument("--mode", choices=("zeros", "mean_path", "input_copy"), required=True)
a = ap.parse_args()
per = {}
for m in ("iso", "ani"):
    per[m] = {}
    if a.mode == "mean_path":
        _, Y = rtlib.batch(m, rtlib.paper_training_elements(m))
        mean = Y.mean(axis=0)
    for e in rtlib.TEST_ELEMENTS:
        x, _ = rtlib.history(m, e)
        if a.mode == "zeros":
            p = np.zeros((x.shape[0], 6))
        elif a.mode == "mean_path":
            p = mean.copy()
        else:
            p = x[:, 1:7].copy()
        per[m][e] = {k: p.copy() for k in rtlib.REF_KEYS}
rtlib.write_outputs(a.sandbox, per)
