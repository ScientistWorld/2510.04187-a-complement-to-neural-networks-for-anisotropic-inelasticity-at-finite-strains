"""Shared helpers for the red-team runs.

Everything here plays the role of a *future agent's method*: it may read
data/, baseline/ and method/ (improve mode), and writes prediction artifacts
in the gym's output format into a sandbox workspace.  The gym's own evaluator
(eval/ + scripts/evaluate_test.sh) is copied verbatim into that sandbox and run
with no arguments, exactly as the hidden test would run it.
"""

from __future__ import annotations

import csv
import json
import os
import pickle
import sys
import time
from glob import glob
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "method"))

from jax import config  # noqa: E402

config.update("jax_enable_x64", True)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax import random  # noqa: E402

import run_constitutive_eval as rce  # noqa: E402  (the reference wrapper)

UPSTREAM_NN = rce.UPSTREAM_NN
RELEASE = WS / "data" / "downloads" / "NN_Ani_Inelastic"
GT_DIR = RELEASE / "01_NN" / "DATA" / "PWTEH"
RESULTS_DIR = RELEASE / "01_NN" / "RESULTS" / "PWTEH"
CACHE = WS / "tmp" / "rt_cache"
EXP_NAMES = {"iso": "isotropic_material_point", "ani": "anisotropic_material_point"}
# Gym-wide stress scales (briefing/evaluation.md); honest runs always write these.
STRESS_SCALES = {"iso": 1406.429, "ani": 1014.538}
TEST_ELEMENTS = [53, 111, 777]
REF_KEYS = ["constitutive_liquid", "constitutive_expm"]
FIBER = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)


def _upstream():
    if str(UPSTREAM_NN) not in sys.path:
        sys.path.insert(0, str(UPSTREAM_NN))
    rce._prepare_upstream_links(RELEASE)
    os.chdir(UPSTREAM_NN)


def raw_history(material: str, element: int) -> np.ndarray:
    return np.loadtxt(str(GT_DIR / material / "plane" / f"element_{element}.txt"), dtype=float)


def history(material: str, element: int) -> tuple[np.ndarray, np.ndarray]:
    """Inputs (T, 7|10) and targets (T, 6) with the reference wrapper's preprocessing."""
    raw = raw_history(material, element)
    raw[..., 4:7] /= np.sqrt(2.0)
    raw[..., 10:13] *= np.sqrt(2.0)
    inputs = raw[:, 0:7]
    if material == "ani":
        inputs = np.concatenate([inputs, np.tile(FIBER, (inputs.shape[0], 1))], axis=1)
    return inputs, raw[:, 7:13].astype(float)


def batch(material: str, elements: list[int]) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = zip(*(history(material, e) for e in elements))
    return np.stack(xs), np.stack(ys)


def all_elements(material: str) -> list[int]:
    return sorted(int(Path(p).stem.split("_")[1]) for p in glob(str(GT_DIR / material / "plane" / "element_*.txt")))


def paper_training_elements(material: str) -> list[int]:
    """The paper's training set: sorted glob element_1*.txt (1111 histories)."""
    files = sorted(glob(str(GT_DIR / material / "plane" / "element_1*.txt")))
    return [int(Path(p).stem.split("_")[1]) for p in files]


def released_params(material: str):
    with (RESULTS_DIR / material / "plane" / "checkpoint.pkl").open("rb") as h:
        return pickle.load(h)


def released_norm(material: str) -> float:
    return rce._load_max_stress(RESULTS_DIR / material / "plane" / "normalization_value.txt")


def _creators(material: str):
    _upstream()
    if material == "iso":
        from TRAINscripts.Train_Liquid_EM import createTrainState as cl
        from TRAINscripts.Train_expm_integrator import createTrainState as ce
    else:
        from TRAINscripts.Train_one_fiber_Liquid_EM import createTrainState as cl
        from TRAINscripts.Train_one_fiber_expm_integrator import createTrainState as ce
    return cl, ce


def predict(material: str, params, inputs: np.ndarray, norm: float, seed: int = 0, chunk: int = 256):
    """LiNN-assisted and exponential-map predictions (MPa), same code path as method/."""
    cl, ce = _creators(material)
    key = random.PRNGKey(seed)
    md = rce._model_dict()
    init_l = jnp.zeros((1, 6))
    init_e = jnp.array([[1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]])
    fmd = {k: v for k, v in md.items()
           if k not in ("hidden_source_dims", "hidden_alpha_dims", "activations_source", "activations_alpha")}
    fparams = {"ScaniCANN_expm_integrator_0": {
        k: v for k, v in params["ScaniCANN_Liquid_EM_0"].items() if k in ("psi", "phi")}}
    ex = jnp.asarray(inputs[:1])
    st_l, _ = cl(key, md, ex, features=None, initial_state=init_l, learning_rate=0.0, dropout_rate=0.0, clip_norm=0.0)
    st_e, _ = ce(key, fmd, ex, features=None, initial_state=init_e, learning_rate=0.0, dropout_rate=0.0, clip_norm=0.0)
    f_l = jax.jit(lambda p, x: st_l.apply_fn({"params": p}, x, features=None, initial_state=init_l,
                                             training=False, rngs={"dropout": key})[0])
    f_e = jax.jit(lambda p, x: st_e.apply_fn({"params": p}, x, features=None, initial_state=init_e,
                                             training=False, rngs={"dropout": key}))
    yl, ye = [], []
    for i in range(0, inputs.shape[0], chunk):
        x = jnp.asarray(inputs[i:i + chunk])
        yl.append(np.asarray(f_l(params, x)) * norm)
        ye.append(np.asarray(f_e(fparams, x)) * norm)
    return np.concatenate(yl), np.concatenate(ye)


def reference_predictions(material: str, elements: list[int], seed: int = 0) -> dict[int, dict[str, np.ndarray]]:
    """Released-checkpoint predictions, cached on disk (tmp/ is gitignored)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    out, todo = {}, []
    for e in elements:
        p = CACHE / f"ref_{material}_{e}_s{seed}.npz"
        if p.exists():
            d = np.load(p)
            out[e] = {"constitutive_liquid": d["liquid"], "constitutive_expm": d["expm"]}
        else:
            todo.append(e)
    if todo:
        x, _ = batch(material, todo)
        yl, ye = predict(material, released_params(material), x, released_norm(material), seed=seed)
        for j, e in enumerate(todo):
            np.savez(CACHE / f"ref_{material}_{e}_s{seed}.npz", liquid=yl[j], expm=ye[j])
            out[e] = {"constitutive_liquid": yl[j], "constitutive_expm": ye[j]}
    return out


def write_outputs(sandbox: Path, per_material: dict, stress_scale: dict | None = None,
                  material_override: dict | None = None) -> None:
    """Write outputs/method/{manifest.json,predictions/*.csv} in the gym's format.

    per_material: {material: {element: {method_key: (T,6) array}}}
    """
    out = sandbox / "outputs" / "method"
    pred_dir = out / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    experiments = {}
    for material, by_elem in per_material.items():
        entries = []
        for element, methods in by_elem.items():
            keys = list(methods)
            csv_path = pred_dir / f"{material}_element_{element:04d}.csv"
            T = next(iter(methods.values())).shape[0]
            with csv_path.open("w", newline="") as h:
                w = csv.writer(h)
                w.writerow(["step"] + [f"{k}_{i}" for k in keys for i in range(6)])
                for t in range(T):
                    w.writerow([t] + [repr(float(v)) for k in keys for v in methods[k][t]])
            entries.append({
                "file": str(csv_path.relative_to(sandbox)),
                "material": (material_override or {}).get(material, material),
                "element": int(element),
                "stress_scale": (stress_scale or STRESS_SCALES)[material],
                "methods": keys,
            })
        experiments[EXP_NAMES[material]] = {"entries": entries}
    (out / "manifest.json").write_text(json.dumps({"experiments": experiments}, indent=2) + "\n")


def normalized_mse(pred: np.ndarray, target: np.ndarray, scale: float) -> float:
    return float(np.mean(((pred - target) / scale) ** 2))


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def __call__(self) -> float:
        return time.time() - self.t0
