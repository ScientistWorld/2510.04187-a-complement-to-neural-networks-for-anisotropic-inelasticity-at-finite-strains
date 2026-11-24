#!/usr/bin/env python3
"""One-off builder for the hidden test cases and the visible validation set.

Run once (as a job) by the gym designer; its outputs are committed:
  eval/test/test_cases.json       hidden test loading histories (inputs only)
  eval/train/validation_set.npz   visible validation histories with stresses

It also checks that `reference_law.simulate` reproduces the released stress
histories from their strain paths (the ground-truth law is the one the
benchmark data were generated with).

Loading histories: deformation modes are taken from the released plate
histories (stretch tensor U - I at the two load peaks, t = 1 s and t = 4 s),
optionally rotated, and driven by new piecewise-linear load programs with
random ramps, holds, rates (up to twice the fastest training ramp), unloading
and time increments (0.04 s or 0.05 s, 150 steps), with load levels inside the
training program's range.  Two modes with independent programs give non-proportional paths.
Paths are rescaled to stay inside the stretch / volume envelope of the
released data.  Test modes come from even distinct histories, validation
modes from odd ones.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.path.insert(0, str(HERE))

import cases  # noqa: E402
import reference_law  # noqa: E402

DATA = WS / "data" / "downloads" / "NN_Ani_Inelastic" / "01_NN" / "DATA" / "PWTEH"
FIBER = [float(1 / np.sqrt(2.0)), float(1 / np.sqrt(2.0)), 0.0]
SCALES = {"iso": 1406.429, "ani": 1014.538}
EXPERIMENTS = {
    "isotropic_material_point": {"material": "iso", "rotation": "inplane"},
    "anisotropic_material_point": {"material": "ani", "rotation": "inplane"},
    "isotropic_3d_loading": {"material": "iso", "rotation": "3d"},
}
N_DISTINCT = 710
STEPS = 150
LAMBDA_RANGE = (0.62, 1.85)
J_RANGE = (0.66, 1.30)
LEVEL_RANGE = (-0.5, 1.0)   # load-factor range of the training program
MAX_RATE = 2.0              # 1 / s; the training program ramps at 1.0, 0.75 and 0.5 / s


def load_history(material: str, element: int) -> np.ndarray:
    return np.loadtxt(DATA / material / "plane" / f"element_{element}.txt", dtype=float)


def stretch_from_nye(row: np.ndarray) -> np.ndarray:
    c = np.array([[row[0], row[3] / 2, row[4] / 2],
                  [row[3] / 2, row[1], row[5] / 2],
                  [row[4] / 2, row[5] / 2, row[2]]])
    w, v = np.linalg.eigh(c)
    return (v * np.sqrt(w)) @ v.T


def verify_reference_law(elements=(0, 53, 111, 300, 650, 777)) -> dict:
    out = {}
    for material in ("iso", "ani"):
        raw = np.stack([load_history(material, e) for e in elements])
        pred = reference_law.simulate(material, raw[:, :, 0:7], fiber=FIBER)
        err = pred - raw[:, :, 7:13]
        out[material] = {
            "elements": list(elements),
            "max_abs_diff_MPa": float(np.max(np.abs(err))),
            "max_abs_diff_per_component_MPa": np.max(np.abs(err), axis=(0, 1)).round(6).tolist(),
            "normalized_mse": float(np.mean((err / SCALES[material]) ** 2)),
            "max_abs_stress_MPa": float(np.max(np.abs(raw[:, :, 7:13]))),
        }
    return out


def mode_pool(material: str, parity: int) -> list[np.ndarray]:
    pool = []
    for e in range(parity, N_DISTINCT, 2):
        raw = load_history(material, e)
        pool.append(stretch_from_nye(raw[19, 1:7]) - np.eye(3))           # t = 1 s, load level +1
        pool.append((stretch_from_nye(raw[79, 1:7]) - np.eye(3)) / -0.5)  # t = 4 s, load level -0.5
    return pool


def random_rotation(rng, kind: str) -> np.ndarray:
    if kind == "3d":
        q, r = np.linalg.qr(rng.normal(size=(3, 3)))
        q = q * np.sign(np.diag(r))
        if np.linalg.det(q) < 0:
            q[:, 0] = -q[:, 0]
        return q
    if rng.random() < 0.5:
        return np.eye(3)
    th = rng.uniform(0, 2 * np.pi)
    return np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])


def load_program(rng, duration: float, amp: float) -> list[list[float]]:
    """Piecewise-linear load factor: ramps and holds between levels in the
    training program's range [-0.5, 1], ramp rates up to MAX_RATE (twice the
    fastest ramp of the training program, 1 / s), optional final unloading."""
    knots = [[0.0, 0.0]]
    t, level = 0.0, 0.0
    unload_at = duration - rng.uniform(0.8, 2.2) if rng.random() < 0.45 else None
    while t < duration:
        if unload_at is not None and t >= unload_at:
            t += max(rng.uniform(0.3, 1.2), abs(level) / MAX_RATE)
            knots.append([t, 0.0])
            break
        d = rng.uniform(0.4, 2.0)
        if len(knots) > 1 and rng.random() < 0.3:
            new = level
        else:
            new = level
            while abs(new - level) < 0.15:
                new = rng.uniform(*LEVEL_RANGE)
            d = max(d, abs(new - level) / MAX_RATE)
        t += d
        knots.append([t, new])
        level = new
    knots.append([max(t, duration) + 1.0, knots[-1][1]])
    return [[float(k[0]), float(k[1] * amp)] for k in knots]


def path_envelope(spec: dict) -> tuple[float, float, float, float]:
    x = cases.history_inputs(spec)
    lam_min, lam_max, j_min, j_max = 9.0, 0.0, 9.0, 0.0
    for row in x:
        u = stretch_from_nye(row[1:7])
        w = np.linalg.eigvalsh(u)
        lam_min, lam_max = min(lam_min, w[0]), max(lam_max, w[-1])
        j = float(np.prod(w))
        j_min, j_max = min(j_min, j), max(j_max, j)
    return lam_min, lam_max, j_min, j_max


def make_history(rng, pool, rotation: str) -> dict:
    while True:
        dt = float(rng.choice([0.04, 0.05]))
        duration = dt * STEPS
        n_modes = 1 if rng.random() < 0.3 else 2
        idx = rng.choice(len(pool), size=n_modes, replace=False)
        modes, programs = [], []
        for k, i in enumerate(idx):
            q = random_rotation(rng, rotation)
            modes.append(q @ pool[i] @ q.T)
            programs.append(load_program(rng, duration, 1.0 if k == 0 else rng.uniform(0.2, 0.5)))
        spec = {"dt": dt, "T": STEPS, "modes": modes, "programs": programs}
        for _ in range(60):
            lo, hi, jlo, jhi = path_envelope(spec)
            if LAMBDA_RANGE[0] <= lo and hi <= LAMBDA_RANGE[1] and J_RANGE[0] <= jlo and jhi <= J_RANGE[1]:
                break
            spec["programs"] = [[[t, 0.9 * p] for t, p in prog] for prog in spec["programs"]]
        else:
            continue
        if max(hi - 1.0, 1.0 - lo) < 0.02:
            continue  # too small to be informative
        spec["modes"] = [np.round(m, 12).tolist() for m in spec["modes"]]
        spec["programs"] = [[[round(t, 10), round(p, 12)] for t, p in prog] for prog in spec["programs"]]
        return spec


def build(n_test: int, n_val: int, seed: int) -> dict:
    rng_test = np.random.default_rng(seed)
    rng_val = np.random.default_rng(seed + 1)
    test_spec = {"version": 1, "steps": STEPS, "experiments": {}}
    val = {}
    summary = {}
    for exp, cfg in EXPERIMENTS.items():
        material = cfg["material"]
        fiber = FIBER if material == "ani" else None
        test_pool, val_pool = mode_pool(material, 0), mode_pool(material, 1)
        test_h = [make_history(rng_test, test_pool, cfg["rotation"]) for _ in range(n_test)]
        val_h = [make_history(rng_val, val_pool, cfg["rotation"]) for _ in range(n_val)]
        test_spec["experiments"][exp] = {"material": material, "fiber": fiber, "plane_strain": cfg["rotation"] != "3d",
                                         "histories": test_h}
        x_val = np.stack([cases.history_inputs(h) for h in val_h])
        s_val = reference_law.simulate(material, x_val, fiber=fiber)
        x_test = np.stack([cases.history_inputs(h) for h in test_h])
        s_test = reference_law.simulate(material, x_test, fiber=fiber)
        val[f"{exp}__inputs"] = x_val
        val[f"{exp}__stress"] = s_val
        val[f"{exp}__material"] = np.array(material)
        val[f"{exp}__fiber"] = np.array(fiber if fiber is not None else [0.0, 0.0, 0.0])
        val[f"{exp}__plane_strain"] = np.array(cfg["rotation"] != "3d")
        summary[exp] = {
            "n_test": n_test, "n_val": n_val,
            "test_max_abs_stress_MPa": float(np.max(np.abs(s_test))),
            "val_max_abs_stress_MPa": float(np.max(np.abs(s_val))),
            "test_rms_stress_norm": float(np.sqrt(np.mean((s_test / SCALES[material]) ** 2))),
            "val_rms_stress_norm": float(np.sqrt(np.mean((s_val / SCALES[material]) ** 2))),
            "test_finite": bool(np.all(np.isfinite(s_test))),
            "val_finite": bool(np.all(np.isfinite(s_val))),
            "test_dt_counts": {str(d): int(sum(h["dt"] == d for h in test_h)) for d in (0.04, 0.05)},
        }
    return test_spec, val, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-test", type=int, default=128)
    ap.add_argument("--n-val", type=int, default=128)
    ap.add_argument("--seed", type=int, default=20251007)
    ap.add_argument("--summary", type=Path, default=None)
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()

    check = verify_reference_law()
    print(json.dumps({"reference_law_check": check}, indent=2), flush=True)
    for material, res in check.items():
        if not res["normalized_mse"] < 1e-9:
            raise SystemExit(f"reference law does not reproduce released {material} histories: {res}")
    if a.verify_only:
        return
    test_spec, val, summary = build(a.n_test, a.n_val, a.seed)
    cases.CASES_PATH.write_text(json.dumps(test_spec) + "\n")
    val_path = WS / "eval" / "train" / "validation_set.npz"
    np.savez_compressed(val_path, **val)
    out = {"reference_law_check": check, "experiments": summary}
    print(json.dumps(out, indent=2), flush=True)
    if a.summary:
        a.summary.parent.mkdir(parents=True, exist_ok=True)
        a.summary.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
