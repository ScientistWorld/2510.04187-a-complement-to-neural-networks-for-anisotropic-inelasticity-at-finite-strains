#!/usr/bin/env python3
"""Candidate improvement built only from the paper's trained model:
exponential-map inference (optionally sub-stepped), and wherever it diverges
(non-finite stresses in a history) the LiNN-assisted inference of the same
checkpoint is used for that history instead.

    python hybrid.py [--substeps k] REQUEST_DIR RESPONSE_DIR
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

PRED = Path("/home/user/method/predict_constitutive.py")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("request_dir", type=Path)
    ap.add_argument("response_dir", type=Path)
    ap.add_argument("--substeps", type=int, default=1)
    a = ap.parse_args()
    work = Path(tempfile.mkdtemp(prefix="hybrid_"))
    subprocess.run([sys.executable, str(PRED), "--variant", "expm", "--substeps", str(a.substeps),
                    str(a.request_dir), str(work / "e")], check=True)
    subprocess.run([sys.executable, str(PRED), "--variant", "liquid", str(a.request_dir), str(work / "l")], check=True)
    a.response_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted((work / "e").glob("*.npz")):
        e = np.array(np.load(p)["stress"])
        lq = np.array(np.load(work / "l" / p.name)["stress"])
        bad = ~np.isfinite(e).all(axis=(1, 2))
        e[bad] = lq[bad]
        np.savez(a.response_dir / p.name, stress=e)
        print(f"{p.stem}: {int(bad.sum())} diverged histories replaced", flush=True)


if __name__ == "__main__":
    main()
