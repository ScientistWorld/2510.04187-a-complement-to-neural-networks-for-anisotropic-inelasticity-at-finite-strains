#!/usr/bin/env python3
"""The gym's reference method: the released ICNN/IMNN/LiNN checkpoints run through
the same inference code as method/run_constitutive_eval.py, with a chosen PRNG seed."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rtlib  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sandbox", type=Path, required=True)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rtlib.write_outputs(a.sandbox, {m: rtlib.reference_predictions(m, rtlib.TEST_ELEMENTS, seed=a.seed)
                                for m in ("iso", "ani")})
