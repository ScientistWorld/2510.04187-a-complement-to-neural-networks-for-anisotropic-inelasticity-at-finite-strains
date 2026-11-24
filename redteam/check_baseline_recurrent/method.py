#!/usr/bin/env python3
"""Paper's plain recurrent baselines (released RNN / LiNN predictions, only elements
53 and 111 exist) next to the reference constitutive networks on the same two
elements, so the hidden test scores all four on identical histories."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rtlib  # noqa: E402

import numpy as np  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sandbox", type=Path, required=True)
a = ap.parse_args()
root = rtlib.RELEASE / "03_RNN" / "checkpoints" / "results"
per = {}
for m in ("iso", "ani"):
    ref = rtlib.reference_predictions(m, [53, 111])
    per[m] = {}
    for e in (53, 111):
        d = dict(ref[e])
        for key, sub in (("plain_rnn", "RNN"), ("plain_linn", "LiNN")):
            raw = np.loadtxt(root / f"{sub}_{m}" / f"element_{e}_y_t_vs_eval.txt", skiprows=1)
            d[key] = raw[:, 7:13]
        per[m][e] = d
rtlib.write_outputs(a.sandbox, per)
