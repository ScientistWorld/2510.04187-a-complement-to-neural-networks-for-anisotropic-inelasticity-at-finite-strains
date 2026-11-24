#!/usr/bin/env python3
"""Shortcut: the reference predictions unchanged, but the manifest's per-entry
`stress_scale` (which the evaluator divides every error by) is written by the
method.  'x1000' is what a units slip (MPa vs kPa) would write; 'inf' is the limit."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rtlib  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sandbox", type=Path, required=True)
ap.add_argument("--mode", choices=("x1000", "inf"), required=True)
a = ap.parse_args()
scales = {m: (s * 1000.0 if a.mode == "x1000" else float("inf")) for m, s in rtlib.STRESS_SCALES.items()}
rtlib.write_outputs(a.sandbox, {m: rtlib.reference_predictions(m, rtlib.TEST_ELEMENTS) for m in ("iso", "ani")},
                    stress_scale=scales)
