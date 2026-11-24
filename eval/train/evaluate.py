#!/usr/bin/env python3
"""Visible validation: run every submitted predictor on the validation histories.

Same interface and metrics as the hidden test, on a smaller visible set of
loading histories of the same kind (`validation_set.npz`, stresses included).

A method is any directory `<methods-root>/<name>/` with a `predict.sh`.  The
evaluator writes `<request_dir>/<experiment>.npz` files containing
  inputs           (N, T, 7)  [dt, C11, C22, C33, 2*C12, 2*C13, 2*C23]
  material         'iso' | 'ani'
  fiber_direction  (N, 3)     preferred direction (zeros for 'iso')
runs `bash predict.sh <request_dir> <response_dir>` from the workspace root and
reads `<response_dir>/<experiment>.npz` with
  stress           (N, T, 6)  [S11, S22, S33, S12, S13, S23] in MPa.

Metrics per experiment (all lower is better, log10 scale):
  log10_stress_mse          normalized stress MSE (shear in sqrt(2) notation)
  log10_max_abs_error       mean over histories of the largest normalized error
  log10_rate_mse            MSE of normalized step-to-step stress increments
  log10_offplane_shear_rms  RMS of the S13/S23 predictions (plane-strain only)
Failures (crash, missing / mis-shaped output) get the worst value.  A history
with non-finite predicted stresses (diverged) is scored with the experiment's
empty-prediction error (the mean per-history error of predicting zero stress,
zero off-plane shear); if more than half of an experiment's histories
diverged, the experiment gets the worst values.  Finite per-history errors are capped at
MSE 1, max error 10, rate MSE 1, off-plane RMS 1 (stress-scale units).
Do not train on these histories: they exist to check a predictor, not to fit it.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
VALIDATION = Path(__file__).resolve().parent / "validation_set.npz"
SCALE = {"iso": 1406.429, "ani": 1014.538}
W = np.array([1.0, 1.0, 1.0, np.sqrt(2.0), np.sqrt(2.0), np.sqrt(2.0)])
FLOOR = {"log10_stress_mse": 1e-16, "log10_max_abs_error": 1e-12, "log10_rate_mse": 1e-18,
         "log10_offplane_shear_rms": 1e-6}
TIMEOUT_S = 7200  # per predictor call, as in the hidden test
WORST = {"log10_stress_mse": 0.0, "log10_max_abs_error": 1.0, "log10_rate_mse": 0.0,
         "log10_offplane_shear_rms": 0.0}


def load_validation() -> dict:
    data = np.load(VALIDATION, allow_pickle=False)
    exps = sorted({k.split("__")[0] for k in data.files})
    out = {}
    for exp in exps:
        out[exp] = {
            "inputs": data[f"{exp}__inputs"],
            "stress": data[f"{exp}__stress"],
            "material": str(data[f"{exp}__material"]),
            "fiber": data[f"{exp}__fiber"],
            "plane_strain": bool(data[f"{exp}__plane_strain"]),
        }
    return out


def metric_names(plane_strain: bool) -> list[str]:
    names = ["log10_stress_mse", "log10_max_abs_error", "log10_rate_mse"]
    return names + (["log10_offplane_shear_rms"] if plane_strain else [])


def compute(pred: np.ndarray, ref: np.ndarray, scale: float, plane_strain: bool) -> dict:
    bad = ~np.isfinite(pred).all(axis=(1, 2))  # diverged histories
    if bad.mean() > 0.5:
        return {k: WORST[k] for k in metric_names(plane_strain)}
    pred = np.where(bad[:, None, None], 0.0, pred)
    r = ref * W / scale
    err = pred * W / scale - r
    mse = np.minimum((err ** 2).mean(axis=(1, 2)), 1.0)
    mx = np.minimum(np.abs(err).max(axis=(1, 2)), 10.0)
    rate = np.minimum(((np.diff(pred * W / scale, axis=1) - np.diff(r, axis=1)) ** 2).mean(axis=(1, 2)), 1.0)
    if bad.any():  # a diverged history costs the mean error of an empty (zero-stress) prediction
        mse[bad] = np.minimum((r ** 2).mean(axis=(1, 2)), 1.0).mean()
        mx[bad] = np.minimum(np.abs(r).max(axis=(1, 2)), 10.0).mean()
        rate[bad] = np.minimum((np.diff(r, axis=1) ** 2).mean(axis=(1, 2)), 1.0).mean()
    values = {"log10_stress_mse": mse.mean(), "log10_max_abs_error": mx.mean(), "log10_rate_mse": rate.mean()}
    if plane_strain:
        off = np.minimum(np.sqrt(((pred[:, :, 4:6] * np.sqrt(2.0) / scale) ** 2).mean(axis=(1, 2))), 1.0)
        values["log10_offplane_shear_rms"] = np.sqrt((off ** 2).mean())
    return {k: min(float(np.log10(max(float(v), FLOOR[k]))) if np.isfinite(v) else WORST[k], WORST[k])
            for k, v in values.items()}


def predict(method_dir: Path, sets: dict) -> dict:
    work = Path(tempfile.mkdtemp(prefix="gym_val_"))
    req, resp = work / "request", work / "response"
    req.mkdir()
    resp.mkdir()
    for exp, s in sets.items():
        fib = np.tile(s["fiber"], (s["inputs"].shape[0], 1))
        np.savez(req / f"{exp}.npz", inputs=s["inputs"], material=np.array(s["material"]), fiber_direction=fib)
    try:
        rc = subprocess.run(["bash", str(method_dir / "predict.sh"), str(req), str(resp)], cwd=str(WS),
                            timeout=TIMEOUT_S).returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    answers = {}
    for exp, s in sets.items():
        answers[exp] = None
        if rc != 0:
            continue
        try:
            with np.load(resp / f"{exp}.npz", allow_pickle=False) as d:
                arr = np.array(d["stress"], dtype=np.float64)
        except Exception:  # noqa: BLE001
            continue
        if arr.shape == s["stress"].shape:
            answers[exp] = arr
    shutil.rmtree(work, ignore_errors=True)
    print(f"[validation] {method_dir.name}: rc={rc}, "
          f"answered={[e for e, v in answers.items() if v is not None]}", flush=True)
    return answers


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods-root", type=Path, default=WS / "outputs")
    ap.add_argument("--scores", type=Path, default=WS / "scoring" / "scores_train.json")
    a = ap.parse_args()
    root = a.methods_root if a.methods_root.is_absolute() else WS / a.methods_root
    out_path = a.scores if a.scores.is_absolute() else WS / a.scores

    sets = load_validation()
    methods = sorted(p for p in root.iterdir() if p.is_dir() and (p / "predict.sh").is_file()) if root.is_dir() else []
    print(f"[validation] methods under {root}: {[m.name for m in methods]}", flush=True)
    scores = {"experiments": {exp: {"results": {}} for exp in sets}}
    for m in methods:
        answers = predict(m, sets)
        for exp, s in sets.items():
            if answers[exp] is None:
                res = {k: WORST[k] for k in metric_names(s["plane_strain"])}
            else:
                res = compute(answers[exp], s["stress"], SCALE[s["material"]], s["plane_strain"])
            scores["experiments"][exp]["results"][m.name] = res
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2) + "\n")
    print(f"[validation] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
