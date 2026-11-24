#!/usr/bin/env python3
"""Where do the reference predictors diverge?

Runs the reference predictors (LiNN and exponential-map inference of the
released checkpoints) on (a) a test-case file, and (b) all 710 distinct
released training histories, and reports per-history finiteness together
with the loading features of each history (rate, level, time step, modes).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

WS = Path("/home/user")
sys.path.insert(0, str(WS / "eval" / "test"))
import cases  # noqa: E402
import reference_law  # noqa: E402

SCALE = {"iso": 1406.429, "ani": 1014.538}
W = np.array([1, 1, 1, np.sqrt(2), np.sqrt(2), np.sqrt(2)])


def features(h: dict) -> dict:
    prog = np.asarray(h["programs"][0])
    dp = np.abs(np.diff(prog[:, 1])) / np.maximum(np.diff(prog[:, 0]), 1e-9)
    duration = h["dt"] * h["T"]
    inside = prog[:, 0] <= duration + 1e-9
    return {"dt": h["dt"], "n_modes": len(h["modes"]), "max_rate": float(dp.max()),
            "max_level": float(np.max(np.abs(prog[inside, 1]))),
            "amp2": float(np.max(np.abs(np.asarray(h["programs"][1])[:, 1]))) if len(h["programs"]) > 1 else 0.0}


def run(variant: str, requests: dict) -> dict:
    work = Path(tempfile.mkdtemp(prefix="diag_"))
    (work / "req").mkdir()
    for name, (x, material, fiber) in requests.items():
        np.savez(work / "req" / f"{name}.npz", inputs=x, material=np.array(material),
                 fiber_direction=np.tile(np.asarray(fiber, float), (x.shape[0], 1)))
    subprocess.run([sys.executable, str(WS / "method" / "predict_constitutive.py"), "--variant", variant,
                    str(work / "req"), str(work / "resp")], check=True)
    out = {}
    for name in requests:
        with np.load(work / "resp" / f"{name}.npz") as d:
            out[name] = np.array(d["stress"])
    return out


def first_bad(p: np.ndarray) -> int:
    bad = ~np.isfinite(p).all(axis=1)
    return int(np.argmax(bad)) if bad.any() else -1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    spec = json.loads(a.cases.read_text())
    requests, feats, targets = {}, {}, {}
    fib_default = [float(1 / np.sqrt(2)), float(1 / np.sqrt(2)), 0.0]
    for exp, e in spec["experiments"].items():
        x = cases.experiment_inputs(e)
        requests[exp] = (x, e["material"], e["fiber"] or [0.0, 0.0, 0.0])
        feats[exp] = [features(h) for h in e["histories"]]
        targets[exp] = reference_law.simulate(e["material"], x, fiber=e["fiber"])
    if a.train:
        base = WS / "data" / "downloads" / "NN_Ani_Inelastic" / "01_NN" / "DATA" / "PWTEH"
        for material in ("iso", "ani"):
            raw = np.stack([np.loadtxt(base / material / "plane" / f"element_{i}.txt") for i in range(710)])
            requests[f"train_{material}"] = (raw[:, :, 0:7], material, fib_default if material == "ani" else [0, 0, 0])
            targets[f"train_{material}"] = raw[:, :, 7:13]
    report = {}
    for variant in ("liquid", "expm"):
        preds = run(variant, requests)
        for name, p in preds.items():
            x, material, _ = requests[name]
            fin = np.isfinite(p).all(axis=(1, 2))
            e = (np.where(fin[:, None, None], p, 0.0) - targets[name]) * W / SCALE[material]
            mse = (e ** 2).mean(axis=(1, 2))
            r = {"n": int(len(fin)), "n_failed": int((~fin).sum()),
                 "failed_idx": np.where(~fin)[0].tolist(),
                 "first_bad_step": [first_bad(p[i]) for i in np.where(~fin)[0]],
                 "log10_mean_mse_finite": float(np.log10(mse[fin].mean())) if fin.any() else None,
                 "log10_median_mse_finite": float(np.log10(np.median(mse[fin]))) if fin.any() else None,
                 "max_abs_pred_finite_MPa": float(np.abs(p[fin]).max()) if fin.any() else None}
            if name in feats:
                f = feats[name]
                for key in ("max_rate", "max_level", "amp2"):
                    vals = np.array([h[key] for h in f])
                    r[f"{key}_failed_mean"] = float(vals[~fin].mean()) if (~fin).any() else None
                    r[f"{key}_ok_mean"] = float(vals[fin].mean()) if fin.any() else None
                for dt in (0.04, 0.05):
                    sel = np.array([h["dt"] == dt for h in f])
                    r[f"fail_rate_dt{dt}"] = float((~fin[sel]).mean())
                for nm in (1, 2):
                    sel = np.array([h["n_modes"] == nm for h in f])
                    r[f"fail_rate_modes{nm}"] = float((~fin[sel]).mean()) if sel.any() else None
                rates = np.array([h["max_rate"] for h in f])
                for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 99)):
                    sel = (rates >= lo) & (rates < hi)
                    r[f"fail_rate_maxrate_{lo}_{hi}"] = float((~fin[sel]).mean()) if sel.any() else None
            report[f"{name}/{variant}"] = r
            print(name, variant, {k: r[k] for k in ("n", "n_failed", "log10_mean_mse_finite")}, flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
