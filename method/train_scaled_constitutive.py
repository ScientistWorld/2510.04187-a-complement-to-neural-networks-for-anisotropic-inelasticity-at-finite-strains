#!/usr/bin/env python3
"""Scaled training wrapper for the paper's constitutive-network method.

The paper trains in two stages: a single-element warmup on the first 40 time
steps, followed by full-dataset training. This wrapper keeps that procedure and
the upstream ICNN/IMNN/LiNN training code intact, but exposes smaller epoch and
element counts for budgeted reproduction jobs.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys
from glob import glob
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

from jax import config

config.update("jax_enable_x64", True)

import flax.linen as nn
import jax.numpy as jnp
import numpy as np
from flax.serialization import to_bytes
from jax.random import key

from run_constitutive_eval import UPSTREAM_NN, WORKSPACE, _model_dict, _prepare_upstream_links


def _load_training_data(material: str, max_elements: int, time_steps: int, exclude: set[int]) -> tuple[jnp.ndarray, jnp.ndarray]:
    data_dir = UPSTREAM_NN / "DATA" / "PWTEH" / material / "plane"
    candidates = sorted(glob(str(data_dir / "element_1*.txt")))
    file_list = []
    for file_path in candidates:
        element_id = int(Path(file_path).stem.split("_")[1])
        if element_id not in exclude:
            file_list.append(file_path)
        if len(file_list) >= max_elements:
            break
    if not file_list:
        raise RuntimeError(f"No training files found for material={material!r}")

    inputs_list = []
    targets_list = []
    for file_path in file_list:
        raw = np.loadtxt(file_path, dtype=float)
        raw[..., 4:7] /= np.sqrt(2.0)
        raw[..., 10:13] *= np.sqrt(2.0)
        raw = raw[:time_steps, :]
        inputs = raw[:, 0:7]
        if material == "ani":
            vec = np.array([1.0, 1.0, 0.0], dtype=float)
            vec /= np.linalg.norm(vec)
            inputs = np.concatenate([inputs, np.tile(vec, (inputs.shape[0], 1))], axis=1)
        inputs_list.append(inputs)
        targets_list.append(raw[:, 7:13])

    inputs_arr = jnp.asarray(np.stack(inputs_list, axis=0))
    targets_arr = jnp.asarray(np.stack(targets_list, axis=0))
    return inputs_arr, targets_arr


def _train_material(args: argparse.Namespace, material: str) -> dict[str, float | str | int]:
    sys.path.insert(0, str(UPSTREAM_NN))
    os.chdir(UPSTREAM_NN)
    if material == "iso":
        from TRAINscripts.Train_Liquid_EM import train_model
    elif material == "ani":
        from TRAINscripts.Train_one_fiber_Liquid_EM import train_model
    else:  # pragma: no cover
        raise ValueError(material)

    inputs, raw_targets = _load_training_data(
        material=material,
        max_elements=args.elements,
        time_steps=args.time_steps,
        exclude=set(args.exclude_elements),
    )
    max_targets = jnp.max(jnp.abs(raw_targets))
    targets = raw_targets / max_targets

    rng_key = key(args.seed)
    model_dict = _model_dict()
    state, losses, best_params, variables, initial_state, best_rng = train_model(
        rng=rng_key,
        model_dict=model_dict,
        inputs=jnp.expand_dims(inputs[0, : args.pretrain_steps, :], axis=0),
        targets=jnp.expand_dims(targets[0, : args.pretrain_steps, :], axis=0),
        features=None,
        learning_rate=args.learning_rate,
        dropout_rate=0.0,
        clip_norm=args.clip_norm,
        num_epochs=args.pretrain_epochs,
        initial_parameters=None,
    )
    state, losses, best_params, variables, initial_state, best_rng = train_model(
        rng=rng_key,
        model_dict=model_dict,
        inputs=inputs,
        targets=targets,
        features=None,
        learning_rate=args.learning_rate,
        dropout_rate=0.0,
        clip_norm=args.clip_norm,
        num_epochs=args.train_epochs,
        initial_parameters=best_params,
    )

    result_dir = args.output / "PWTEH" / material / "plane"
    if result_dir.exists():
        shutil.rmtree(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / "checkpoint.msgpack").write_bytes(to_bytes(best_params))
    with (result_dir / "checkpoint.pkl").open("wb") as handle:
        pickle.dump(best_params, handle)
    with (result_dir / "losses.txt").open("w") as handle:
        handle.write("epoch\tloss\tloss1\tloss2\n")
        for idx, loss_row in enumerate(losses, 1):
            handle.write(
                f"{idx}\t{float(loss_row['loss']):.8e}\t"
                f"{float(loss_row['loss1']):.8e}\t{float(loss_row['loss2']):.8e}\n"
            )
    (result_dir / "normalization_value.txt").write_text(f"max_targets = {float(max_targets):.8e}\n")

    return {
        "material": material,
        "elements": int(inputs.shape[0]),
        "time_steps": int(inputs.shape[1]),
        "pretrain_epochs": args.pretrain_epochs,
        "train_epochs": args.train_epochs,
        "final_loss": float(losses[-1]["loss"]) if losses else float("nan"),
        "final_stress_loss": float(losses[-1]["loss1"]) if losses else float("nan"),
        "final_evolution_loss": float(losses[-1]["loss2"]) if losses else float("nan"),
        "normalization": float(max_targets),
        "checkpoint": str((result_dir / "checkpoint.pkl").relative_to(WORKSPACE)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", type=Path, default=WORKSPACE / "data" / "downloads" / "NN_Ani_Inelastic")
    parser.add_argument("--output", type=Path, default=WORKSPACE / "checkpoints" / "scaled_constitutive")
    parser.add_argument("--materials", choices=("iso", "ani"), nargs="+", default=["iso"])
    parser.add_argument("--elements", type=int, default=8)
    parser.add_argument("--time-steps", type=int, default=80)
    parser.add_argument("--pretrain-steps", type=int, default=40)
    parser.add_argument("--pretrain-epochs", type=int, default=50)
    parser.add_argument("--train-epochs", type=int, default=150)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--clip-norm", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exclude-elements", type=int, nargs="*", default=[53, 111, 777])
    args = parser.parse_args()

    release = args.release if args.release.is_absolute() else WORKSPACE / args.release
    args.output = args.output if args.output.is_absolute() else WORKSPACE / args.output
    args.output = args.output.resolve()
    _prepare_upstream_links(release.resolve())

    summaries = [_train_material(args, material) for material in args.materials]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "training_summary.json").write_text(json.dumps({"runs": summaries}, indent=2) + "\n")
    print(json.dumps({"runs": summaries}, indent=2))


if __name__ == "__main__":
    main()
