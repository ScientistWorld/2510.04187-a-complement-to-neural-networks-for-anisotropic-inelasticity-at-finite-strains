#!/usr/bin/env python3
"""Convert the paper's released recurrent-baseline TSVs into eval artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


WORKSPACE = Path(__file__).resolve().parents[1]
STRESS_SCALES = {"iso": 1406.429, "ani": 1014.538}
EXPERIMENT_NAMES = {"iso": "isotropic_material_point", "ani": "anisotropic_material_point"}
METHOD_DIRS = {"plain_rnn": "RNN", "plain_linn": "LiNN"}


def _load_tsv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = np.loadtxt(path, skiprows=1)
    targets = raw[:, 1:7]
    predictions = raw[:, 7:13]
    return targets, predictions


def _write_csv(
    output_dir: Path,
    material: str,
    element: int,
    targets: np.ndarray,
    predictions: dict[str, np.ndarray],
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{material}_element_{element:04d}.csv"
    columns = ["step"] + [f"target_{i}" for i in range(6)]
    for method_name in predictions:
        columns.extend(f"{method_name}_{i}" for i in range(6))

    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for step in range(targets.shape[0]):
            row = [step] + targets[step].tolist()
            for method_name in predictions:
                row.extend(predictions[method_name][step].tolist())
            writer.writerow(row)

    return {
        "file": str(csv_path.relative_to(WORKSPACE)),
        "material": material,
        "element": element,
        "stress_scale": STRESS_SCALES[material],
        "methods": list(predictions),
    }


def convert_release(release: Path, output: Path, elements: list[int]) -> None:
    result_root = release / "03_RNN" / "checkpoints" / "results"
    if not result_root.exists():
        raise FileNotFoundError(f"Missing released recurrent baseline results: {result_root}")

    predictions_dir = output / "predictions"
    experiments: dict[str, dict] = {}
    for material in ("iso", "ani"):
        entries = []
        for element in elements:
            predictions = {}
            targets_by_method = {}
            for method_name, method_prefix in METHOD_DIRS.items():
                path = result_root / f"{method_prefix}_{material}" / f"element_{element}_y_t_vs_eval.txt"
                targets, preds = _load_tsv(path)
                targets_by_method[method_name] = targets
                predictions[method_name] = preds
            first_targets = next(iter(targets_by_method.values()))
            if any(not np.allclose(first_targets, targets) for targets in targets_by_method.values()):
                raise ValueError(f"Target mismatch across baseline methods for {material} element {element}")
            entries.append(_write_csv(predictions_dir, material, element, first_targets, predictions))

        descriptor = "isotropic" if material == "iso" else "anisotropic"
        experiments[EXPERIMENT_NAMES[material]] = {
            "description": (
                f"Released plain recurrent {descriptor} baseline predictions "
                "from the paper's 03_RNN artifacts."
            ),
            "entries": entries,
        }

    output.mkdir(parents=True, exist_ok=True)
    (output / "manifest.json").write_text(json.dumps({"experiments": experiments}, indent=2) + "\n")
    print(f"Wrote recurrent baseline artifacts under {output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", type=Path, default=WORKSPACE / "data" / "downloads" / "NN_Ani_Inelastic")
    parser.add_argument("--output", type=Path, default=WORKSPACE / "outputs" / "baseline")
    parser.add_argument("--elements", type=int, nargs="+", default=[53, 111])
    args = parser.parse_args()

    release = args.release if args.release.is_absolute() else WORKSPACE / args.release
    output = args.output if args.output.is_absolute() else WORKSPACE / args.output
    convert_release(release.resolve(), output.resolve(), args.elements)


if __name__ == "__main__":
    main()
