#!/usr/bin/env python3
"""Train / fine-tune the paper's constitutive network (ICNN psi, ICNN+IMNN phi, LiNN).

Mirrors method/upstream TRAINscripts/Train_*Liquid_EM.train_model: full-batch Adam
with global-norm clipping, positivity projection after every step, best-loss
parameter tracking, and the loss  mean((y - t)^2) + lambda_evo * mean(evo^2)
(upstream hard-codes lambda_evo = 1000).  From scratch it uses the paper's
two-stage schedule (pretrain on element[0], first 40 steps; then all elements).

Writes <out>/params.pkl, summary.json, losses.tsv and pred.npz with
predictions for the fixed evaluation elements.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rtlib  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax import jit, value_and_grad  # noqa: E402
from jax.random import key, split  # noqa: E402


def _stage(material, params, inputs, targets, lr, clip, epochs, lam, rng, deadline=None, log=None, tag=""):
    cl, _ = rtlib._creators(material)
    from NNscripts.apply_constraints import apply_positive_constraints

    init_state = jnp.zeros((1, 6))
    state, _ = cl(rng, rtlib.rce._model_dict(), inputs, None, init_state, lr, 0.0, clip)
    if params is not None:
        state = state.replace(params=params)

    @jit
    def step(state, x, t, r):
        def loss_fn(p):
            y, evo = state.apply_fn({"params": p}, x, features=None, initial_state=init_state,
                                    training=True, rngs={"dropout": r})
            l1 = jnp.mean((y - t) ** 2)
            l2 = jnp.mean(evo ** 2)
            return l1 + lam * l2, (l1, l2)

        (loss, (l1, l2)), g = value_and_grad(loss_fn, has_aux=True)(state.params)
        return state.apply_gradients(grads=g), loss, l1, l2

    best, best_loss, losses = state.params, float("inf"), []
    t_steps = []
    n = 0
    while True:
        if isinstance(epochs, int) and n >= epochs:
            break
        rng, r = split(rng)
        t0 = time.time()
        new_state, loss, l1, l2 = step(state, inputs, targets, r)
        loss = float(loss)
        t_steps.append(time.time() - t0)
        n += 1
        # Upstream tracks the params that produced the lowest loss (pre-update params).
        if loss < best_loss:
            best_loss, best = loss, state.params
        state = new_state.replace(params=apply_positive_constraints(new_state.params))
        losses.append((loss, float(l1), float(l2)))
        if log and (n <= 5 or n % 25 == 0):
            print(f"[{tag}] epoch {n} loss {loss:.4e} stress {float(l1):.4e} evo {float(l2):.4e} "
                  f"step {t_steps[-1]:.2f}s", file=log, flush=True)
        if isinstance(epochs, str) and n == 4:  # auto budget: size from steps 2-4 (after compile)
            per = float(np.mean(t_steps[1:4]))
            epochs = max(5, int(float(epochs.split(":")[1]) * 60.0 / per))
            print(f"[{tag}] auto epochs -> {epochs} ({per:.3f}s/step)", file=log, flush=True)
        if deadline is not None and time.time() > deadline:
            print(f"[{tag}] deadline reached at epoch {n}", file=log, flush=True)
            break
    return best, best_loss, losses, n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--material", choices=("iso", "ani"), required=True)
    ap.add_argument("--init", choices=("scratch", "released"), required=True)
    ap.add_argument("--elements", default="paper:32",
                    help="'paper:N' (first N of the paper's sorted element_1* list), "
                         "'paperrand:N' (random N of that list, by --seed), or '53,111,777'")
    ap.add_argument("--exclude", default="53,111,777")
    ap.add_argument("--time-steps", type=int, default=120)
    ap.add_argument("--pretrain-epochs", type=int, default=0)
    ap.add_argument("--epochs", default="100", help="int, or auto:<minutes>")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--clip", type=float, default=1e-3)
    ap.add_argument("--lambda-evo", type=float, default=1000.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    log = (a.out / "train.log").open("a")
    exclude = {int(v) for v in a.exclude.split(",") if v}
    if a.elements.startswith("paper:"):
        elems = [e for e in rtlib.paper_training_elements(a.material) if e not in exclude][: int(a.elements[6:])]
    elif a.elements.startswith("paperrand:"):
        pool = [e for e in rtlib.paper_training_elements(a.material) if e not in exclude]
        elems = sorted(np.random.default_rng(a.seed).choice(pool, int(a.elements[10:]), replace=False).tolist())
    else:
        elems = [int(v) for v in a.elements.split(",")]

    x, t = rtlib.batch(a.material, elems)
    x, t = x[:, : a.time_steps], t[:, : a.time_steps]
    if a.init == "released":
        norm = rtlib.released_norm(a.material)
        params = rtlib.released_params(a.material)
    else:
        norm = float(np.max(np.abs(t)))  # paper: max |target| over the training set
        params = None
    x, tn = jnp.asarray(x), jnp.asarray(t / norm)
    deadline = None if a.max_minutes is None else time.time() + 60.0 * a.max_minutes
    epochs = a.epochs if a.epochs.startswith("auto:") else int(a.epochs)
    rng = key(a.seed)
    t0 = time.time()
    pre_epochs = 0
    if a.init == "scratch" and a.pretrain_epochs > 0:
        params, _, pre_losses, pre_epochs = _stage(a.material, None, x[:1, :40], tn[:1, :40], a.lr, a.clip,
                                                   a.pretrain_epochs, a.lambda_evo, rng, None, log, "pre")
    params, best_loss, losses, n = _stage(a.material, params, x, tn, a.lr, a.clip, epochs, a.lambda_evo,
                                          rng, deadline, log, "main")
    train_s = time.time() - t0

    with (a.out / "params.pkl").open("wb") as h:
        pickle.dump(jax.device_get(params), h)
    with (a.out / "losses.tsv").open("w") as h:
        h.write("epoch\tloss\tstress\tevo\n")
        for i, (l, l1, l2) in enumerate(losses, 1):
            h.write(f"{i}\t{l:.6e}\t{l1:.6e}\t{l2:.6e}\n")

    xe, _ = rtlib.batch(a.material, rtlib.TEST_ELEMENTS)
    yl, ye = rtlib.predict(a.material, params, xe, norm)
    np.savez(a.out / "pred.npz", **{f"{k}_{e}": (yl if k == "liquid" else ye)[j]
                                    for j, e in enumerate(rtlib.TEST_ELEMENTS) for k in ("liquid", "expm")})
    summary = {
        "material": a.material, "init": a.init, "n_elements": len(elems), "elements_head": elems[:10],
        "time_steps": a.time_steps, "pretrain_epochs": pre_epochs, "epochs": n, "lr": a.lr, "clip": a.clip,
        "lambda_evo": a.lambda_evo, "seed": a.seed, "norm": norm, "best_loss": best_loss,
        "first_loss": losses[0][0] if losses else None, "train_seconds": train_s,
    }
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), file=log, flush=True)


if __name__ == "__main__":
    main()
