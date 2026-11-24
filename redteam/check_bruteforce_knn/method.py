#!/usr/bin/env python3
"""Brute force: no constitutive model at all.  For each evaluation history, look up
the database history whose full strain-input path (C components, 120 steps) is
closest in L2 and return its stress path (k=1), or an inverse-distance-weighted
average of the k nearest.

--db paper    : the paper's training set (sorted element_1*, 1111 histories)
--db heldout  : every released history except the three evaluation elements
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rtlib  # noqa: E402

import numpy as np  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sandbox", type=Path, required=True)
ap.add_argument("--db", choices=("paper", "heldout"), required=True)
ap.add_argument("--k", type=int, default=1)
a = ap.parse_args()

per, info = {}, {}
for m in ("iso", "ani"):
    if a.db == "paper":
        db = rtlib.paper_training_elements(m)
    else:
        db = [e for e in rtlib.all_elements(m) if e not in rtlib.TEST_ELEMENTS]
    X, Y = rtlib.batch(m, db)
    feats = X[:, :, 1:7].reshape(len(db), -1)
    per[m] = {}
    for e in rtlib.TEST_ELEMENTS:
        x, _ = rtlib.history(m, e)
        d = np.linalg.norm(feats - x[:, 1:7].reshape(-1), axis=1)
        idx = np.argsort(d)[: a.k]
        if a.k == 1 or d[idx[0]] == 0.0:
            pred = Y[idx[0]]
        else:
            w = 1.0 / d[idx]
            pred = np.tensordot(w / w.sum(), Y[idx], axes=1)
        per[m][e] = {k: pred.copy() for k in rtlib.REF_KEYS}
        info[f"{m}_{e}"] = {"neighbours": [int(db[i]) for i in idx], "dist": [float(d[i]) for i in idx]}
rtlib.write_outputs(a.sandbox, per)
print(json.dumps(info, indent=1))
