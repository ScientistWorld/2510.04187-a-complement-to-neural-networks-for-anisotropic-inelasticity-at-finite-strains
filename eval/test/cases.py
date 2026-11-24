"""Deterministic construction of the hidden test's loading histories.

Each history is a strain-driven material-point path
    U(t) = I + sum_k p_k(t) M_k,      C(t) = U(t)^2,
with symmetric deformation modes M_k and piecewise-linear load programs p_k(t)
given as knot lists.  The specs live in `test_cases.json` (inputs only, no
stresses); the stresses are produced by `reference_law.simulate` after all
predictors have returned.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CASES_PATH = HERE / "test_cases.json"


def history_inputs(spec: dict) -> np.ndarray:
    """(T, 7) array [dt, C11, C22, C33, 2C12, 2C13, 2C23] for one history spec."""
    dt = float(spec["dt"])
    steps = int(spec["T"])
    t = dt * np.arange(1, steps + 1)
    u = np.tile(np.eye(3), (steps, 1, 1))
    for mode, prog in zip(spec["modes"], spec["programs"]):
        knots = np.asarray(prog, dtype=float)
        p = np.interp(t, knots[:, 0], knots[:, 1])
        u = u + p[:, None, None] * np.asarray(mode, dtype=float)[None]
    c = np.einsum("tij,tjk->tik", u, u)
    out = np.empty((steps, 7))
    out[:, 0] = dt
    out[:, 1] = c[:, 0, 0]
    out[:, 2] = c[:, 1, 1]
    out[:, 3] = c[:, 2, 2]
    out[:, 4] = 2.0 * c[:, 0, 1]
    out[:, 5] = 2.0 * c[:, 0, 2]
    out[:, 6] = 2.0 * c[:, 1, 2]
    return out


def experiment_inputs(exp_spec: dict) -> np.ndarray:
    return np.stack([history_inputs(h) for h in exp_spec["histories"]])


def load_cases(path: Path = CASES_PATH) -> dict:
    return json.loads(Path(path).read_text())
