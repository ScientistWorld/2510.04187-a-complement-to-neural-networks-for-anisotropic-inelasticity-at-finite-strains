#!/usr/bin/env python3
"""Run the released constitutive-network method on material-point histories.

Helper module for method/predict_constitutive.py (the gym predictor): model
configuration, checkpoint / normalization loading and upstream path setup.
Its own CLI writes the legacy per-element CSV artifacts of earlier
iterations, which the current evaluators no longer read.

This is a thin, non-plotting wrapper around the paper's own JAX/Flax
implementation. It loads either the released trained checkpoint or a compatible
checkpoint supplied with --checkpoint-root, evaluates both available inference
variants, and writes plain CSV artifacts for eval/.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import shutil
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

from jax import config

config.update("jax_enable_x64", True)

import flax.linen as nn
import jax.numpy as jnp
import numpy as np
from jax import random


WORKSPACE = Path(__file__).resolve().parents[1]
UPSTREAM_NN = WORKSPACE / "method" / "upstream" / "01_NN"


def _prepare_upstream_links(release: Path) -> None:
    """Expose downloaded data/checkpoints at the paths expected upstream."""
    for name in ("DATA", "RESULTS"):
        target = release / "01_NN" / name
        link = UPSTREAM_NN / name
        if not target.exists():
            raise FileNotFoundError(f"Missing released {name} directory: {target}")
        if link.is_symlink():
            if link.resolve() == target.resolve():
                continue
            link.unlink()
        elif link.exists():
            if link.is_dir() and not any(link.iterdir()):
                shutil.rmtree(link)
            else:
                continue
        link.symlink_to(target, target_is_directory=True)


def _load_max_stress(path: Path) -> float:
    text = path.read_text().strip()
    try:
        return float(text.split("=")[1])
    except Exception as exc:  # pragma: no cover - defensive error message
        raise ValueError(f"Could not parse normalization value from {path}: {text!r}") from exc


def _model_dict() -> dict:
    return {
        "hidden_dims_convex": [16, 16, 16, 16],
        "activations_convex": [jnp.exp, nn.softplus, nn.softplus, nn.softplus],
        "output_activation": nn.softplus,
        "hidden_dims_non_convex": [],
        "activations_non_convex": [],
        "hidden_f_dims": [16, 16, 16],
        "activations_f": [nn.tanh, nn.tanh, nn.softplus],
        "hidden_u_dims": [],
        "activations_u": [],
        "output_dim_ICNN": 4,
        "hidden_y_dims": [16, 16, 16],
        "activations_y": [jnp.exp, nn.relu, nn.relu],
        "hidden_x_dims": [],
        "activations_x": [],
        "hidden_source_dims": [12, 12, 8, 8],
        "hidden_alpha_dims": [12, 12, 8, 8],
        "activations_source": [nn.gelu, nn.gelu, nn.gelu, nn.gelu],
        "activations_alpha": [nn.gelu, nn.gelu, nn.gelu, nn.gelu],
    }


def _load_history(data_path: Path) -> tuple[jnp.ndarray, np.ndarray]:
    raw = np.loadtxt(str(data_path), dtype=float)
    raw[..., 4:7] /= np.sqrt(2.0)
    raw[..., 10:13] *= np.sqrt(2.0)
    inputs = jnp.expand_dims(jnp.asarray(raw[:, 0:7]), axis=0)
    targets = raw[:, 7:13].astype(float)
    return inputs, targets


def _write_predictions(
    output_dir: Path,
    material: str,
    element: int,
    targets: np.ndarray,
    y_liquid: np.ndarray,
    y_expm: np.ndarray,
    max_stress: float,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{material}_element_{element:04d}.csv"
    columns = (
        ["step"]
        + [f"target_{i}" for i in range(6)]
        + [f"constitutive_liquid_{i}" for i in range(6)]
        + [f"constitutive_expm_{i}" for i in range(6)]
    )
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for step in range(targets.shape[0]):
            writer.writerow(
                [step]
                + targets[step].tolist()
                + y_liquid[step].tolist()
                + y_expm[step].tolist()
            )

    return {
        "file": str(csv_path.relative_to(WORKSPACE)),
        "material": material,
        "element": element,
        "stress_scale": max_stress,
        "methods": ["constitutive_liquid", "constitutive_expm"],
    }


def run_element(material: str, element: int, output_dir: Path, checkpoint_root: Path | None = None) -> dict:
    sys.path.insert(0, str(UPSTREAM_NN))
    os.chdir(UPSTREAM_NN)
    if material == "iso":
        from TRAINscripts.Train_Liquid_EM import createTrainState as create_liquid
        from TRAINscripts.Train_expm_integrator import createTrainState as create_expm_integrator
    elif material == "ani":
        from TRAINscripts.Train_one_fiber_Liquid_EM import createTrainState as create_liquid
        from TRAINscripts.Train_one_fiber_expm_integrator import createTrainState as create_expm_integrator
    else:  # pragma: no cover - argparse restricts this
        raise ValueError(f"Unsupported material: {material}")

    data_dir = UPSTREAM_NN / "DATA" / "PWTEH" / material / "plane"
    if checkpoint_root is None:
        result_dir = UPSTREAM_NN / "RESULTS" / "PWTEH" / material / "plane"
    else:
        result_dir = checkpoint_root / "PWTEH" / material / "plane"
    inputs, targets = _load_history(data_dir / f"element_{element}.txt")
    if material == "ani":
        vec = jnp.array([1.0, 1.0, 0.0])
        vec = vec / jnp.linalg.norm(vec)
        batch, steps, _ = inputs.shape
        vec_bt3 = jnp.broadcast_to(vec, (batch, steps, vec.shape[0]))
        inputs = jnp.concatenate([inputs, vec_bt3], axis=-1)
    max_stress = _load_max_stress(result_dir / "normalization_value.txt")

    with (result_dir / "checkpoint.pkl").open("rb") as handle:
        loaded_params = pickle.load(handle)

    rng_key = random.PRNGKey(0)
    model_dict = _model_dict()
    initial_liquid = jnp.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    state_liquid, _ = create_liquid(
        rng_key,
        model_dict,
        inputs,
        features=None,
        initial_state=initial_liquid,
        learning_rate=0.0,
        dropout_rate=0.0,
        clip_norm=0.0,
    )
    y_liquid, _ = state_liquid.apply_fn(
        {"params": loaded_params},
        inputs,
        features=None,
        initial_state=initial_liquid,
        training=False,
        rngs={"dropout": rng_key},
    )
    y_liquid = np.asarray(y_liquid[0]) * max_stress

    initial_expm = jnp.array([[1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]])
    filtered_model_dict = {
        key: value
        for key, value in model_dict.items()
        if key not in ("hidden_source_dims", "hidden_alpha_dims", "activations_source", "activations_alpha")
    }
    state_expm, _ = create_expm_integrator(
        rng_key,
        filtered_model_dict,
        inputs,
        features=None,
        initial_state=initial_expm,
        learning_rate=0.0,
        dropout_rate=0.0,
        clip_norm=0.0,
    )
    filtered_params = {
        "ScaniCANN_expm_integrator_0": {
            key: value
            for key, value in loaded_params["ScaniCANN_Liquid_EM_0"].items()
            if key in ("psi", "phi")
        }
    }
    y_expm = state_expm.apply_fn(
        {"params": filtered_params},
        inputs,
        features=None,
        initial_state=initial_expm,
        training=False,
        rngs={"dropout": rng_key},
    )
    y_expm = np.asarray(y_expm[0]) * max_stress

    return _write_predictions(output_dir, material, element, targets, y_liquid, y_expm, max_stress)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", type=Path, default=WORKSPACE / "data" / "downloads" / "NN_Ani_Inelastic")
    parser.add_argument("--output", type=Path, default=WORKSPACE / "outputs" / "method")
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=None,
        help="Optional root containing PWTEH/<material>/plane/checkpoint.pkl and normalization_value.txt.",
    )
    parser.add_argument("--materials", choices=("iso", "ani"), nargs="+", default=["iso"])
    parser.add_argument("--elements", type=int, nargs="+", default=[53])
    args = parser.parse_args()

    release = args.release if args.release.is_absolute() else WORKSPACE / args.release
    release = release.resolve()
    output = args.output if args.output.is_absolute() else WORKSPACE / args.output
    output = output.resolve()
    checkpoint_root = None
    if args.checkpoint_root is not None:
        checkpoint_root = args.checkpoint_root if args.checkpoint_root.is_absolute() else WORKSPACE / args.checkpoint_root
        checkpoint_root = checkpoint_root.resolve()
    if not release.exists():
        raise FileNotFoundError(
            f"Missing Zenodo release at {release}. Run scripts/download.sh before submitting jobs."
        )
    _prepare_upstream_links(release)

    predictions_dir = output / "predictions"
    experiments = {}
    for material in args.materials:
        entries = [run_element(material, element, predictions_dir, checkpoint_root) for element in args.elements]
        exp_name = "isotropic_material_point" if material == "iso" else "anisotropic_material_point"
        descriptor = "isotropic" if material == "iso" else "anisotropic"
        experiments[exp_name] = {
            "description": f"PWTEH {descriptor} plane-strain material-point stress prediction.",
            "entries": entries,
        }
    manifest = {"experiments": experiments}
    if checkpoint_root is not None:
        try:
            manifest["checkpoint_root"] = str(checkpoint_root.relative_to(WORKSPACE))
        except ValueError:
            manifest["checkpoint_root"] = str(checkpoint_root)
    output.mkdir(parents=True, exist_ok=True)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote predictions and manifest under {output}")


if __name__ == "__main__":
    main()
