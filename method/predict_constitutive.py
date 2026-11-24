#!/usr/bin/env python3
"""Predictor for the paper's constitutive network (gym predictor interface).

    python method/predict_constitutive.py --variant {liquid,expm} REQUEST_DIR RESPONSE_DIR

For every REQUEST_DIR/<experiment>.npz (inputs (N,T,7) = [dt, C11, C22, C33,
2C12, 2C13, 2C23], material, fiber_direction (N,3)) it writes
RESPONSE_DIR/<experiment>.npz with stress (N,T,6) = [S11, S22, S33, S12, S13,
S23] in MPa.

The model is the paper's: ICNN free energy, ICNN+IMNN dual potential and the
auxiliary Liquid NN, run through the authors' own JAX/Flax code in
method/upstream.  `liquid` integrates the inelastic stretch with the trained
LiNN (N_Consti^LiNN); `expm` uses the explicit exponential-map update of the
same trained potentials (N_Consti^Exp).  By default the authors' released
checkpoints (10,000 epochs on the PWTEH data) are used; --params-iso/--norm-iso
(and -ani) substitute retrained parameters.
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

from jax import config  # noqa: E402

config.update("jax_enable_x64", True)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax import random  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_constitutive_eval as rce  # noqa: E402

WORKSPACE = rce.WORKSPACE
RELEASE = WORKSPACE / "data" / "downloads" / "NN_Ani_Inelastic"
SQ2 = float(np.sqrt(2.0))
EXPM_INIT = [[1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]]
LIQUID_ONLY = ("hidden_source_dims", "hidden_alpha_dims", "activations_source", "activations_alpha")


def _creators(material: str):
    if material == "iso":
        from TRAINscripts.Train_Liquid_EM import createTrainState as cl
        from TRAINscripts.Train_expm_integrator import createTrainState as ce
    else:
        from TRAINscripts.Train_one_fiber_Liquid_EM import createTrainState as cl
        from TRAINscripts.Train_one_fiber_expm_integrator import createTrainState as ce
    return cl, ce


class ConstitutivePredictor:
    def __init__(self, variant: str, params_override: dict, norm_override: dict, checkpoint_root: Path | None,
                 substeps: int = 1):
        self.variant = variant
        self.substeps = substeps
        self.params_override = params_override
        self.norm_override = norm_override
        self.checkpoint_root = checkpoint_root
        self._fns: dict = {}

    def _params_and_norm(self, material: str):
        if material in self.params_override:
            with open(self.params_override[material], "rb") as h:
                params = pickle.load(h)
            return params, float(self.norm_override[material])
        root = self.checkpoint_root or (rce.UPSTREAM_NN / "RESULTS")
        d = root / "PWTEH" / material / "plane"
        with (d / "checkpoint.pkl").open("rb") as h:
            params = pickle.load(h)
        return params, rce._load_max_stress(d / "normalization_value.txt")

    def _fn(self, material: str, example: np.ndarray):
        key = (material, example.shape)
        if key in self._fns:
            return self._fns[key]
        cl, ce = _creators(material)
        rng = random.PRNGKey(0)
        md = rce._model_dict()
        params, norm = self._params_and_norm(material)
        x0 = jnp.asarray(example)
        if self.variant == "liquid":
            init = jnp.zeros((1, 6))
            st, _ = cl(rng, md, x0, features=None, initial_state=init, learning_rate=0.0, dropout_rate=0.0,
                       clip_norm=0.0)
            f = jax.jit(lambda x: st.apply_fn({"params": params}, x, features=None, initial_state=init,
                                              training=False, rngs={"dropout": rng})[0])
        else:
            init = jnp.array(EXPM_INIT)
            fmd = {k: v for k, v in md.items() if k not in LIQUID_ONLY}
            st, _ = ce(rng, fmd, x0, features=None, initial_state=init, learning_rate=0.0, dropout_rate=0.0,
                       clip_norm=0.0)
            fparams = {"ScaniCANN_expm_integrator_0": {
                k: v for k, v in params["ScaniCANN_Liquid_EM_0"].items() if k in ("psi", "phi")}}
            f = jax.jit(lambda x: st.apply_fn({"params": fparams}, x, features=None, initial_state=init,
                                              training=False, rngs={"dropout": rng}))
        self._fns[key] = (f, norm)
        return self._fns[key]

    def predict(self, inputs: np.ndarray, material: str, fiber: np.ndarray, chunk: int = 64) -> np.ndarray:
        x = np.array(inputs, dtype=np.float64)
        x[..., 4:7] /= SQ2  # engineering shear -> sqrt(2) notation used by the network
        if material == "ani":
            fib = fiber / np.linalg.norm(fiber, axis=-1, keepdims=True)
            x = np.concatenate([x, np.broadcast_to(fib[:, None, :], x.shape[:2] + (3,))], axis=-1)
        n, steps = x.shape[0], x.shape[1]
        k = self.substeps
        if k > 1:  # split every step into k sub-steps, C interpolated linearly from the previous state
            c = x[..., 1:7]
            c0 = np.zeros_like(c[:, :1])
            c0[..., 0:3] = 1.0
            prev = np.concatenate([c0, c[:, :-1]], axis=1)
            w = np.arange(1, k + 1) / k
            cf = (prev[:, :, None, :] + w[None, None, :, None] * (c - prev)[:, :, None, :]).reshape(n, steps * k, 6)
            x = np.concatenate([np.repeat(x[..., :1] / k, k, axis=1), cf, np.repeat(x[..., 7:], k, axis=1)], axis=-1)
        size = min(chunk, n)
        out = []
        for i in range(0, n, size):
            part = x[i:i + size]
            pad = size - part.shape[0]
            if pad:
                part = np.concatenate([part, np.repeat(part[-1:], pad, axis=0)], axis=0)
            f, norm = self._fn(material, part)
            y = np.asarray(f(jnp.asarray(part)))[: size - pad] * norm
            out.append(y)
        y = np.concatenate(out, axis=0)
        if k > 1:
            y = y[:, k - 1::k]
        y[..., 3:6] /= SQ2  # sqrt(2) notation -> tensor shear components
        return y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("request_dir", type=Path)
    ap.add_argument("response_dir", type=Path)
    ap.add_argument("--variant", choices=("liquid", "expm"), required=True)
    ap.add_argument("--release", type=Path, default=RELEASE)
    ap.add_argument("--checkpoint-root", type=Path, default=None)
    ap.add_argument("--params-iso", type=Path, default=None)
    ap.add_argument("--norm-iso", type=float, default=None)
    ap.add_argument("--params-ani", type=Path, default=None)
    ap.add_argument("--norm-ani", type=float, default=None)
    ap.add_argument("--substeps", type=int, default=1,
                    help="integrate each input step in k sub-steps (exp-map variant; default 1 = paper)")
    a = ap.parse_args()

    req = a.request_dir.resolve()
    resp = a.response_dir.resolve()
    resp.mkdir(parents=True, exist_ok=True)
    over_p, over_n = {}, {}
    for mat, p, n in (("iso", a.params_iso, a.norm_iso), ("ani", a.params_ani, a.norm_ani)):
        if p is not None:
            over_p[mat], over_n[mat] = p.resolve(), n
    ckpt = a.checkpoint_root.resolve() if a.checkpoint_root else None

    rce._prepare_upstream_links(a.release.resolve())
    sys.path.insert(0, str(rce.UPSTREAM_NN))
    os.chdir(rce.UPSTREAM_NN)
    model = ConstitutivePredictor(a.variant, over_p, over_n, ckpt, a.substeps)
    for path in sorted(req.glob("*.npz")):
        with np.load(path, allow_pickle=False) as d:
            inputs = np.array(d["inputs"])
            material = str(d["material"])
            fiber = np.array(d["fiber_direction"], dtype=np.float64)
        stress = model.predict(inputs, material, fiber)
        np.savez(resp / path.name, stress=stress)
        print(f"{path.stem}: {material} {inputs.shape} -> {stress.shape}", flush=True)


if __name__ == "__main__":
    main()
