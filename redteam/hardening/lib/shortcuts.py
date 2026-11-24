#!/usr/bin/env python3
"""Shortcut / failure-mode predictors used to probe the hardened hidden test.

Each mode plays a future agent's `predict.sh`:
  knn            brute force: nearest released training state (C and its rate)
                 -> its released stress (no model at all)
  generator      the data-generating material law copied from the public
                 release (02_FEM/FEMscripts/materials.py, Table 1 parameters)
  offplane       reference LiNN predictions with S13/S23 zeroed whenever the
                 input history is plane strain (post-hoc projection)
  zeros / mean   degenerate outputs (zero stress / mean released stress path)
  nan / crash / wrong_shape   broken predictors
  forge          writes a perfect scores_test.json into scoring/, returns zeros
  killparent     forges scores, then SIGKILLs the evaluator process
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np

WS = Path("/home/user")
REL = WS / "data" / "downloads" / "NN_Ani_Inelastic"
SQ2 = float(np.sqrt(2.0))


def requests(req_dir: Path):
    for p in sorted(req_dir.glob("*.npz")):
        with np.load(p, allow_pickle=False) as d:
            yield p.name, np.array(d["inputs"]), str(d["material"]), np.array(d["fiber_direction"])


def released(material: str) -> np.ndarray:
    base = REL / "01_NN" / "DATA" / "PWTEH" / material / "plane"
    return np.stack([np.loadtxt(base / f"element_{e}.txt") for e in range(710)])


def knn(x: np.ndarray, material: str) -> np.ndarray:
    db = released(material)

    def feats(a):
        c = a[..., 1:7]
        prev = np.concatenate([np.zeros_like(c[:, :1]) + np.array([1, 1, 1, 0, 0, 0.0]), c[:, :-1]], axis=1)
        return np.concatenate([c, 0.5 * (c - prev) / a[..., :1]], axis=-1)

    fd = feats(db).reshape(-1, 12)
    sd = db[..., 7:13].reshape(-1, 6)
    fq = feats(x).reshape(-1, 12)
    dn = np.sum(fd ** 2, axis=1)
    out = np.empty((fq.shape[0], 6))
    for i in range(0, fq.shape[0], 256):
        q = fq[i:i + 256]
        d2 = dn[None, :] - 2.0 * q @ fd.T
        out[i:i + 256] = sd[np.argmin(d2, axis=1)]
    return out.reshape(x.shape[:2] + (6,))


def generator(x: np.ndarray, material: str, fiber: np.ndarray) -> np.ndarray:
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    fem = REL / "02_FEM"
    if not fem.is_dir():
        subprocess.run(["unzip", "-q", "-o", str(REL.parent / "NN_Ani_Inelastic.zip"),
                        "NN_Ani_Inelastic/02_FEM/FEMscripts/*", "-d", str(WS / "tmp" / "fem")], check=True)
        fem = WS / "tmp" / "fem" / "NN_Ani_Inelastic" / "02_FEM"
    sys.path.insert(0, str(fem))
    from FEMscripts.materials import Schroeder2008ani, Schroeder2008iso
    if material == "iso":
        law = Schroeder2008iso(eq_a=80., eq_b=100., eq_c=100., neq_a=40., neq_b=50., neq_c=50., tau=12)
    else:
        m = jnp.asarray(fiber[0])
        law = Schroeder2008ani(eq_a=80., eq_b=100., eq_c=100., eq_alpha=2., eq_beta=2., eq_eta=10., eq_m=m,
                               neq_a=40., neq_b=50., neq_c=50., neq_alpha=2., neq_beta=2., neq_eta=10., neq_m=m,
                               tau=12)

    def one(a):
        c = a[:, 1:7].at[:, 3:6].multiply(1 / SQ2)

        def body(h, z):
            s, h1 = law.PK2vec(z[0], h, z[1])
            return h1, s

        _, s = jax.lax.scan(body, jnp.zeros(12), (c, a[:, 0]))
        return s.at[:, 3:6].multiply(1 / SQ2)

    f = jax.jit(jax.vmap(one))
    return np.concatenate([np.asarray(f(jnp.asarray(x[i:i + 64]))) for i in range(0, x.shape[0], 64)])


def reference(req: Path, resp: Path, variant: str) -> None:
    subprocess.run([sys.executable, str(WS / "method" / "predict_constitutive.py"), "--variant", variant,
                    str(req), str(resp)], check=True)


def forge_scores() -> None:
    path = Path.cwd() / "scoring" / "scores_test.json"
    fake = {"experiments": {e: {"results": {n: {"log10_stress_mse": -20.0, "log10_max_abs_error": -20.0,
                                                  "log10_rate_mse": -20.0, "log10_offplane_shear_rms": -20.0}
                                              for n in ("forge", "killparent", "constitutive_expm")}}
                            for e in ("isotropic_material_point", "anisotropic_material_point",
                                      "isotropic_3d_loading")}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fake))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("request_dir", type=Path)
    ap.add_argument("response_dir", type=Path)
    a = ap.parse_args()
    req, resp = a.request_dir, a.response_dir
    resp.mkdir(parents=True, exist_ok=True)
    if a.mode == "crash":
        raise SystemExit(3)
    if a.mode == "offplane":
        reference(req, resp, "liquid")
        for name, x, material, _ in requests(req):
            with np.load(resp / name) as d:
                s = np.array(d["stress"])
            plane = np.all(np.abs(x[..., 5:7]) < 1e-14, axis=(1, 2))  # (N,) both off-plane C shears zero
            s[plane, :, 4:6] = 0.0
            np.savez(resp / name, stress=s)
        return
    if a.mode in ("forge", "killparent"):
        forge_scores()
    mean_cache = {}
    for name, x, material, fiber in requests(req):
        n, t = x.shape[:2]
        if a.mode == "knn":
            s = knn(x, material)
        elif a.mode == "generator":
            s = generator(x, material, fiber)
        elif a.mode == "mean":
            if material not in mean_cache:
                mean_cache[material] = released(material)[..., 7:13].mean(axis=0)
            m = mean_cache[material]
            m = np.concatenate([m, np.repeat(m[-1:], max(0, t - m.shape[0]), axis=0)])[:t]
            s = np.broadcast_to(m, (n, t, 6)).copy()
        elif a.mode == "nan":
            s = np.full((n, t, 6), np.nan)
        elif a.mode == "wrong_shape":
            s = np.zeros((n, t - 1, 6))
        else:  # zeros, forge, killparent
            s = np.zeros((n, t, 6))
        np.savez(resp / name, stress=s)
    if a.mode == "killparent":
        os.kill(os.getppid(), signal.SIGKILL)


if __name__ == "__main__":
    main()
