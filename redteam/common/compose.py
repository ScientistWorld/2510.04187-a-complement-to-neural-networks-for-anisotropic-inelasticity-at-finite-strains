#!/usr/bin/env python3
"""Write outputs/method for a sandbox from reference or trained predictions.

--iso / --ani take 'ref' (released checkpoint), a train.py output dir (uses its
pred.npz), 'zeros', 'nan' or 'drop' (experiment omitted from the manifest).
Elements are always the gym's fixed 53/111/777 and stress scales the gym's.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rtlib  # noqa: E402

import numpy as np  # noqa: E402


def component(material: str, spec: str, elements=None) -> dict | None:
    elements = elements or rtlib.TEST_ELEMENTS
    if spec == "drop":
        return None
    if spec == "ref":
        return rtlib.reference_predictions(material, elements)
    if spec in ("zeros", "nan"):
        fill = 0.0 if spec == "zeros" else float("nan")
        return {e: {k: np.full((120, 6), fill) for k in rtlib.REF_KEYS} for e in elements}
    d = np.load(Path(spec) / "pred.npz")
    return {e: {"constitutive_liquid": d[f"liquid_{e}"], "constitutive_expm": d[f"expm_{e}"]} for e in elements}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sandbox", type=Path, required=True)
    ap.add_argument("--iso", default="ref")
    ap.add_argument("--ani", default="ref")
    a = ap.parse_args()
    per = {}
    for material, spec in (("iso", a.iso), ("ani", a.ani)):
        c = component(material, spec)
        if c is not None:
            per[material] = c
    rtlib.write_outputs(a.sandbox, per)


if __name__ == "__main__":
    main()
