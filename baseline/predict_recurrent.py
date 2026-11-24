#!/usr/bin/env python3
"""Predictor for the paper's recurrent baselines without physics priors.

    python baseline/predict_recurrent.py --model {rnn,linn} REQUEST_DIR RESPONSE_DIR

Runs the authors' released plain Elman RNN (N_RNN) or plain Liquid NN (N_LiNN)
checkpoints from 03_RNN of the Zenodo release on every request file, same
predictor interface as the method (see briefing/evaluation.md).  Inputs are
[dt, C] with the release's preprocessing; the anisotropic baselines were
trained without the fibre direction, as in the paper.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from jax import config

config.update("jax_enable_x64", False)

import flax.linen as nn  # noqa: E402
import flax.serialization as serialization  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

WS = Path(__file__).resolve().parents[1]
RNN_DIR = WS / "data" / "downloads" / "NN_Ani_Inelastic" / "03_RNN"
SQ2 = float(np.sqrt(2.0))
FILES = {
    ("rnn", "iso"): ("rnn_iso.params", "rnn_iso_max_targets.npy"),
    ("rnn", "ani"): ("rnn_ani.params", "rnn_ani_max_targets.npy"),
    ("linn", "iso"): ("LiNN_iso_liquidnn.params", "LiNN_iso_max_targets.npy"),
    ("linn", "ani"): ("LiNN_ani_liquidnn.params", "LiNN_ani_max_targets.npy"),
}


def build(model: str):
    sys.path.insert(0, str(RNN_DIR))
    if model == "rnn":
        from RNN import SimpleFlexibleRNN
        return SimpleFlexibleRNN(rnn_hidden_dims=[64, 64, 64, 64, 64], state_dim=6, output_dim=6,
                                 activations=[nn.gelu] * 5)
    from LiNN import LiquidNN
    return LiquidNN(hidden_source_dims=[64, 64, 64, 64], hidden_alpha_dims=[64, 64, 64, 64], state_dim=6,
                    output_dim=6, dt=0.05, activations_source=[nn.gelu] * 4, activations_alpha=[nn.gelu] * 4)


def make_apply(net, params):
    return jax.jit(lambda xx: net.apply(params, xx))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("request_dir", type=Path)
    ap.add_argument("response_dir", type=Path)
    ap.add_argument("--model", choices=("rnn", "linn"), required=True)
    a = ap.parse_args()
    a.response_dir.mkdir(parents=True, exist_ok=True)
    net = build(a.model)
    cache = {}
    for path in sorted(a.request_dir.glob("*.npz")):
        with np.load(path, allow_pickle=False) as d:
            inputs = np.array(d["inputs"], dtype=np.float64)
            material = str(d["material"])
        x = inputs.copy()
        x[..., 4:7] /= SQ2
        if material not in cache:
            pfile, sfile = FILES[(a.model, material)]
            template = net.init(jax.random.PRNGKey(42), jnp.ones((1,) + x.shape[1:], dtype=jnp.float32))
            params = serialization.from_bytes(template, (RNN_DIR / "checkpoints" / pfile).read_bytes())
            scale = float(np.load(RNN_DIR / "checkpoints" / sfile))
            cache[material] = (make_apply(net, params), scale)
        f, scale = cache[material]
        y = np.asarray(f(jnp.asarray(x, dtype=jnp.float32)), dtype=np.float64) * scale
        y[..., 3:6] /= SQ2
        np.savez(a.response_dir / path.name, stress=y)
        print(f"{path.stem}: {material} {inputs.shape} -> {y.shape}", flush=True)


if __name__ == "__main__":
    main()
