"""Reference material law that defines the ground truth of the hidden test.

This is the classical finite-strain viscoelastic model the benchmark data were
generated with (an equilibrium spring in parallel with a spring-dashpot
branch; isotropic and one-fibre anisotropic versions, explicit exponential
update of the inelastic stretch).  It mirrors the data-generation code of the
original release step for step (same invariants, same Newton-Schulz square
root, same explicit integration) so that strain-driven integration along a
released history reproduces the released stresses.

Conventions (identical to the benchmark history files):
  inputs[..., 0]   = time increment dt
  inputs[..., 1:7] = C11, C22, C33, 2*C12, 2*C13, 2*C23      (engineering shear)
  output[..., 0:6] = S11, S22, S33, S12, S13, S23            (tensor components, MPa)

The hidden test only calls `simulate` after every submitted predictor has
returned; nothing here is written to disk.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

_SQ2 = float(np.sqrt(2.0))

ISO_PARAMS = dict(eq_a=80.0, eq_b=100.0, eq_c=100.0, neq_a=40.0, neq_b=50.0, neq_c=50.0, tau=12.0)
ANI_PARAMS = dict(eq_a=80.0, eq_b=100.0, eq_c=100.0, eq_alpha=2.0, eq_beta=2.0, eq_eta=10.0,
                  neq_a=40.0, neq_b=50.0, neq_c=50.0, neq_alpha=2.0, neq_beta=2.0, neq_eta=10.0,
                  tau=12.0)


def _vec2ten(v):
    return jnp.array([
        [v[0], v[3] / _SQ2, v[4] / _SQ2],
        [v[3] / _SQ2, v[1], v[5] / _SQ2],
        [v[4] / _SQ2, v[5] / _SQ2, v[2]],
    ])


def _ten2vec(t):
    return jnp.array([t[0, 0], t[1, 1], t[2, 2], _SQ2 * t[0, 1], _SQ2 * t[0, 2], _SQ2 * t[1, 2]])


def _sqrtm_newton_schulz(a, max_iters: int = 20, tol: float = 1e-6):
    norm_a = jnp.linalg.norm(a, axis=(-2, -1), keepdims=True)
    y = a / norm_a
    eye = jnp.eye(a.shape[-1], dtype=a.dtype)
    z = jnp.tile(eye, (*a.shape[:-2], 1, 1))

    def cond(state):
        k, _, _, res = state
        return jnp.logical_and(res > tol, k < max_iters)

    def body(state):
        k, y, z, _ = state
        y_new = 0.5 * (y @ (3 * eye - z @ y))
        z_new = 0.5 * (3 * eye - z @ y) @ z
        res = jnp.linalg.norm(y_new @ y_new - y @ y, ord="fro")
        return (k + 1, y_new, z_new, res)

    _, y, _, _ = jax.lax.while_loop(cond, body, (0, y, z, jnp.inf))
    return y * jnp.sqrt(norm_a)


def _rotation_to(m):
    v = m / jnp.linalg.norm(m)
    e1 = jnp.array([1.0, 0.0, 0.0])
    k = jnp.cross(e1, v)
    k_norm = jnp.linalg.norm(k)

    def rodrigues(k, k_norm):
        k = k / k_norm
        theta = jnp.arccos(jnp.clip(jnp.dot(e1, v), -1.0, 1.0))
        kx = jnp.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        return jnp.eye(3) + jnp.sin(theta) * kx + (1 - jnp.cos(theta)) * (kx @ kx)

    safe = jnp.where(k_norm < 1e-8, 1.0, k_norm)
    return jnp.where(k_norm < 1e-8, jnp.eye(3), rodrigues(k, safe))


def _basic(a):
    i1 = jnp.trace(a)
    i2 = 0.5 * (i1 ** 2 - jnp.trace(a @ a))
    i3 = jnp.linalg.det(a)
    return i1, i2, i3


def _stress_invariants(s):
    i1 = jnp.trace(s)
    dev = s - i1 / 3.0 * jnp.eye(3)
    j2 = 0.5 * jnp.trace(dev @ dev)
    return i1, j2


class _IsoLaw:
    def __init__(self, p):
        self.p = p
        self.eq_d = 2 * p["eq_a"] + 4 * p["eq_b"] + 2 * p["eq_c"]
        self.neq_d = 2 * p["neq_a"] + 4 * p["neq_b"] + 2 * p["neq_c"]

    @staticmethod
    def _psi(c, a, b, cc, d):
        i1, i2, i3 = _basic(c)
        return a * i1 + b * i2 + cc * i3 - d * 0.5 * jnp.log(i3)

    def eq_psi(self, cvec):
        p = self.p
        return self._psi(_vec2ten(cvec), p["eq_a"], p["eq_b"], p["eq_c"], self.eq_d)

    def neq_psi(self, cvec, civec):
        p = self.p
        ce = _vec2ten(cvec) @ jnp.linalg.inv(_vec2ten(civec))
        return self._psi(ce, p["neq_a"], p["neq_b"], p["neq_c"], self.neq_d)

    def omega(self, sigvec, ui):
        p = self.p
        i1, j2 = _stress_invariants(_vec2ten(sigvec))
        return 1.0 / 18.0 / p["neq_c"] * i1 ** 2 + 2.0 / (p["neq_a"] + p["neq_b"]) * j2


class _AniLaw(_IsoLaw):
    def __init__(self, p, fiber):
        self.p = p
        self.fiber = jnp.asarray(fiber, dtype=jnp.float64)
        self.eq_d = 2 * p["eq_a"] + 4 * p["eq_b"] + 2 * p["eq_c"] + 2 * p["eq_eta"]
        self.neq_d = 2 * p["neq_a"] + 4 * p["neq_b"] + 2 * p["neq_c"] + 2 * p["neq_eta"]

    @staticmethod
    def _psi_ani(c, a, b, cc, d, eta, alpha, g):
        i1, i2, i3 = _basic(c)
        cof = jnp.linalg.det(c) * jnp.linalg.inv(c)
        i4, i5, i1g = jnp.trace(c @ g), jnp.trace(cof @ g), jnp.trace(g)
        return (a * i1 + b * i2 + cc * i3 - d * 0.5 * jnp.log(i3)
                + eta / (alpha * jnp.power(i1g, alpha)) * (jnp.power(i4, alpha) + jnp.power(i5, alpha)))

    def _metric(self, beta):
        g_ref = jnp.diag(jnp.array([beta ** 2, 1.0 / beta, 1.0 / beta]))
        r = _rotation_to(self.fiber)
        return r @ g_ref @ r.T

    def eq_psi(self, cvec):
        p = self.p
        return self._psi_ani(_vec2ten(cvec), p["eq_a"], p["eq_b"], p["eq_c"], self.eq_d,
                             p["eq_eta"], p["eq_alpha"], self._metric(p["eq_beta"]))

    def neq_psi(self, cvec, civec):
        p = self.p
        ci = _vec2ten(civec)
        ce = _vec2ten(cvec) @ jnp.linalg.inv(ci)
        g_int = ci @ self._metric(p["neq_beta"])
        return self._psi_ani(ce, p["neq_a"], p["neq_b"], p["neq_c"], self.neq_d,
                             p["neq_eta"], p["neq_alpha"], g_int)

    def omega(self, sigvec, ui):
        p = self.p
        sig = _vec2ten(sigvec)
        v = self.fiber / jnp.linalg.norm(self.fiber)
        m = ui @ jnp.outer(v, v) @ jnp.linalg.inv(ui)
        i1, j2 = _stress_invariants(sig)
        i4 = jnp.trace(sig @ m)
        i5 = jnp.trace(sig @ sig @ m)
        return (1.0 / 18.0 / p["neq_c"] * i1 ** 2 + 2.0 / (p["neq_a"] + p["neq_b"]) * j2
                + 0.5 / p["neq_eta"] * (i4 ** 2 + i5))


def _step(law, cvec, hist0, dt):
    c0 = _vec2ten(hist0[0:6]) + jnp.eye(3)
    ui0 = _vec2ten(hist0[6:12]) + jnp.eye(3)
    ci0 = ui0 @ ui0
    sigma = -2.0 * ui0 @ _vec2ten(jax.grad(law.neq_psi, argnums=1)(_ten2vec(c0), _ten2vec(ci0))) @ ui0
    di = 1.0 / law.p["tau"] * _vec2ten(jax.grad(law.omega, argnums=0)(_ten2vec(sigma), ui0))
    ci = ui0 @ jax.scipy.linalg.expm(2.0 * dt * di) @ ui0
    ui = _sqrtm_newton_schulz(ci)
    civec = _ten2vec(ci)
    pk2 = 2.0 * _vec2ten(jax.grad(law.neq_psi, argnums=0)(cvec, civec))
    pk2 = pk2 + 2.0 * _vec2ten(jax.grad(law.eq_psi, argnums=0)(cvec))
    hist1 = jnp.concatenate([_ten2vec(_vec2ten(cvec) - jnp.eye(3)), _ten2vec(ui - jnp.eye(3))])
    return _ten2vec(pk2), hist1


def _make_runner(law):
    def one_history(inputs):
        dt = inputs[:, 0]
        cvec = inputs[:, 1:7].at[:, 3:6].multiply(1.0 / _SQ2)  # engineering shear -> sqrt(2) notation

        def body(hist, x):
            s, hist1 = _step(law, x[0], hist, x[1])
            return hist1, s

        _, s = jax.lax.scan(body, jnp.zeros(12), (cvec, dt))
        return s.at[:, 3:6].multiply(1.0 / _SQ2)  # sqrt(2) notation -> tensor components

    return jax.jit(jax.vmap(one_history))


_RUNNERS: dict = {}


def simulate(material: str, inputs: np.ndarray, fiber=None, chunk: int = 64) -> np.ndarray:
    """Strain-driven stress response S (N, T, 6) of the reference law along `inputs` (N, T, 7)."""
    if material == "iso":
        key = ("iso",)
        if key not in _RUNNERS:
            _RUNNERS[key] = _make_runner(_IsoLaw(ISO_PARAMS))
    elif material == "ani":
        fib = tuple(float(v) for v in np.asarray(fiber, dtype=float).reshape(3))
        key = ("ani", fib)
        if key not in _RUNNERS:
            _RUNNERS[key] = _make_runner(_AniLaw(ANI_PARAMS, np.array(fib)))
    else:
        raise ValueError(f"unknown material {material!r}")
    run = _RUNNERS[key]
    x = np.asarray(inputs, dtype=np.float64)
    out = []
    for i in range(0, x.shape[0], chunk):
        part = x[i:i + chunk]
        pad = chunk - part.shape[0]
        if pad:
            part = np.concatenate([part, np.repeat(part[-1:], pad, axis=0)], axis=0)
        out.append(np.asarray(run(jnp.asarray(part)))[: chunk - pad])
    return np.concatenate(out, axis=0)
