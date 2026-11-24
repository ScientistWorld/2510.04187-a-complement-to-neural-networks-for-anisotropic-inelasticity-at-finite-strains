#!/usr/bin/env python3
"""Hidden test: run every submitted predictor on unseen loading histories.

A method is any directory `<methods-root>/<name>/` that contains an executable
`predict.sh`.  For every method the evaluator

  1. writes one request file per experiment into a fresh temporary directory
     (`<experiment>.npz` with `inputs` (N, T, 7) = [dt, C11, C22, C33, 2C12,
     2C13, 2C23], `material`, `fiber_direction` (N, 3)),
  2. runs `bash predict.sh <request_dir> <response_dir>` from the workspace
     root, and
  3. reads `<response_dir>/<experiment>.npz` with `stress` (N, T, 6) =
     [S11, S22, S33, S12, S13, S23] in MPa.

The loading histories are new strain paths (`test_cases.json`); their
reference stresses are computed in memory with `reference_law.py` only after
every predictor has returned.  Everything on the other side of the comparison
(histories, materials, stress scales, metrics, worst values) is fixed here.

A predictor that crashes, times out, returns a missing or mis-shaped response,
or leaves an experiment unanswered, receives the worst value of every metric
of that experiment.  A history whose predicted stresses are not finite
(diverged) is scored with the experiment's empty-prediction error (the mean
per-history error of predicting zero stress); if more than half of an
experiment's histories diverged, the experiment counts as failed (worst
values).  Finite per-history errors are capped at the stress scale.  Scores are written for every method
found on disk, to `scoring/scores_test.json` by default.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
sys.path.insert(0, str(HERE))

# Import everything the scoring needs *before* any predictor runs.
import cases  # noqa: E402
import reference_law  # noqa: E402

STRESS_SCALE = {"iso": 1406.429, "ani": 1014.538}
VOIGT_WEIGHT = np.array([1.0, 1.0, 1.0, np.sqrt(2.0), np.sqrt(2.0), np.sqrt(2.0)])
# metric -> (floor of the raw quantity, worst log10 value)
METRICS = {
    "log10_stress_mse": (1e-16, 0.0),
    "log10_max_abs_error": (1e-12, 1.0),
    "log10_rate_mse": (1e-18, 0.0),
    "log10_offplane_shear_rms": (1e-6, 0.0),
}
PREDICTOR_TIMEOUT_S = 7200


def experiment_metric_names(plane_strain: bool) -> list[str]:
    names = ["log10_stress_mse", "log10_max_abs_error", "log10_rate_mse"]
    if plane_strain:
        names.append("log10_offplane_shear_rms")
    return names


def worst(plane_strain: bool) -> dict[str, float]:
    return {m: METRICS[m][1] for m in experiment_metric_names(plane_strain)}


def score(pred: np.ndarray, target: np.ndarray, scale: float, plane_strain: bool) -> tuple[dict, dict]:
    """Experiment metrics.  A history whose prediction is not finite (diverged)
    is scored with the experiment's empty-prediction error: the mean
    per-history error that predicting zero stress gets on this experiment's
    histories (MSE, max error, rate MSE), and zero off-plane shear.  If more than
    half of the histories diverged, the experiment counts as failed and gets the
    worst value of every metric.  Finite per-history errors are capped at MSE 1,
    max error 10, rate MSE 1 and off-plane RMS 1 (units of the stress scale)."""
    failed = ~np.all(np.isfinite(pred), axis=(1, 2))
    p = np.where(failed[:, None, None], 0.0, pred)
    t = target * VOIGT_WEIGHT / scale
    e = p * VOIGT_WEIGHT / scale - t
    per_hist_mse = np.minimum(np.mean(e ** 2, axis=(1, 2)), 1.0)
    per_hist_max = np.minimum(np.max(np.abs(e), axis=(1, 2)), 10.0)
    de = np.diff(p * VOIGT_WEIGHT / scale, axis=1) - np.diff(t, axis=1)
    per_hist_rate = np.minimum(np.mean(de ** 2, axis=(1, 2)), 1.0)
    if failed.any():  # empty-prediction error, averaged over the experiment's histories
        per_hist_mse[failed] = np.mean(np.minimum(np.mean(t ** 2, axis=(1, 2)), 1.0))
        per_hist_max[failed] = np.mean(np.minimum(np.max(np.abs(t), axis=(1, 2)), 10.0))
        per_hist_rate[failed] = np.mean(np.minimum(np.mean(np.diff(t, axis=1) ** 2, axis=(1, 2)), 1.0))
    raw = {
        "log10_stress_mse": float(np.mean(per_hist_mse)),
        "log10_max_abs_error": float(np.mean(per_hist_max)),
        "log10_rate_mse": float(np.mean(per_hist_rate)),
    }
    details = {"per_history_mse": per_hist_mse, "per_history_max_abs_error": per_hist_max,
               "per_history_rate_mse": per_hist_rate, "per_history_failed": failed.astype(np.int8)}
    if plane_strain:
        off = p[:, :, 4:6] * np.sqrt(2.0) / scale
        per_hist_off = np.minimum(np.sqrt(np.mean(off ** 2, axis=(1, 2))), 1.0)
        raw["log10_offplane_shear_rms"] = float(np.sqrt(np.mean(per_hist_off ** 2)))
        details["per_history_offplane_rms"] = per_hist_off
    if failed.mean() > 0.5:
        return worst(plane_strain), details
    out = {}
    for name, value in raw.items():
        floor, worst_value = METRICS[name]
        v = float(np.log10(max(value, floor))) if np.isfinite(value) else worst_value
        out[name] = min(v, worst_value)
    return out, details


def discover_methods(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir() and (p / "predict.sh").is_file())


def write_scores(path: Path, results: dict, plane: dict) -> None:
    scores = {"experiments": {exp: {"results": {}} for exp in plane}}
    for method, per_exp in results.items():
        for exp in plane:
            scores["experiments"][exp]["results"][method] = per_exp.get(exp, worst(plane[exp]))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(scores, indent=2) + "\n")
    os.replace(tmp, path)


def run_predictor(method_dir: Path, requests: dict, log_dir: Path | None) -> dict:
    """Return {experiment: stress array or None}."""
    work = Path(tempfile.mkdtemp(prefix="gym_test_"))
    req_dir, resp_dir = work / "request", work / "response"
    req_dir.mkdir()
    resp_dir.mkdir()
    for exp, req in requests.items():
        np.savez(req_dir / f"{exp}.npz", inputs=req["inputs"], material=np.array(req["material"]),
                 fiber_direction=req["fiber_direction"])
    log_path = (log_dir / f"{method_dir.name}.log") if log_dir else work / "predict.log"
    try:
        with open(log_path, "w") as log:
            proc = subprocess.run(["bash", str(method_dir / "predict.sh"), str(req_dir), str(resp_dir)],
                                  cwd=str(WORKSPACE), stdout=log, stderr=subprocess.STDOUT,
                                  timeout=PREDICTOR_TIMEOUT_S)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    except Exception as exc:  # noqa: BLE001
        rc = f"error: {exc}"
    out = {}
    for exp, req in requests.items():
        stress = None
        if rc == 0:
            try:
                with np.load(resp_dir / f"{exp}.npz", allow_pickle=False) as d:
                    arr = np.array(d["stress"], dtype=np.float64)
                if arr.shape == req["inputs"].shape[:2] + (6,):
                    stress = arr  # non-finite histories are scored as failed histories
            except Exception:  # noqa: BLE001
                stress = None
        out[exp] = stress
    shutil.rmtree(work, ignore_errors=True)
    print(f"[test] {method_dir.name}: rc={rc}, answered={[e for e, s in out.items() if s is not None]}",
          flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods-root", type=Path, default=WORKSPACE / "outputs")
    ap.add_argument("--scores", type=Path, default=WORKSPACE / "scoring" / "scores_test.json")
    ap.add_argument("--details", type=Path, default=None, help="optional per-history error dump (.npz)")
    ap.add_argument("--log-dir", type=Path, default=None)
    ap.add_argument("--fail-all", action="store_true",
                    help="write the worst value for every method found (used if a run dies)")
    a = ap.parse_args()
    root = a.methods_root if a.methods_root.is_absolute() else WORKSPACE / a.methods_root
    scores_path = a.scores if a.scores.is_absolute() else WORKSPACE / a.scores

    spec = cases.load_cases()
    plane = {exp: bool(e["plane_strain"]) for exp, e in spec["experiments"].items()}
    methods = discover_methods(root)
    print(f"[test] methods under {root}: {[m.name for m in methods]}", flush=True)
    if a.fail_all:
        write_scores(scores_path, {m.name: {} for m in methods}, plane)
        print(f"[test] wrote worst values for all methods to {scores_path}")
        return

    requests = {}
    for exp, e in spec["experiments"].items():
        x = cases.experiment_inputs(e)
        fiber = np.tile(np.asarray(e["fiber"] or [0.0, 0.0, 0.0], dtype=float), (x.shape[0], 1))
        requests[exp] = {"inputs": x, "material": e["material"], "fiber_direction": fiber}

    # Until scoring finishes, every method stands at its worst value.
    write_scores(scores_path, {m.name: {} for m in methods}, plane)
    if a.log_dir:
        a.log_dir.mkdir(parents=True, exist_ok=True)

    predictions = {m.name: run_predictor(m, requests, a.log_dir) for m in methods}

    # Reference stresses: built in memory, only now that every predictor has returned.
    targets = {}
    for exp, e in spec["experiments"].items():
        targets[exp] = reference_law.simulate(e["material"], requests[exp]["inputs"], fiber=e["fiber"])

    results, details = {}, {}
    for name, per_exp in predictions.items():
        results[name] = {}
        for exp, e in spec["experiments"].items():
            pred = per_exp.get(exp)
            if pred is None:
                results[name][exp] = worst(plane[exp])
                continue
            vals, det = score(pred, targets[exp], STRESS_SCALE[e["material"]], plane[exp])
            results[name][exp] = vals
            for k, v in det.items():
                details[f"{name}__{exp}__{k}"] = v
    write_scores(scores_path, results, plane)
    if a.details:
        a.details.parent.mkdir(parents=True, exist_ok=True)
        np.savez(a.details, **details)
    print(f"[test] wrote {scores_path}", flush=True)


if __name__ == "__main__":
    main()
