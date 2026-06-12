#!/usr/bin/env python3
"""Visible train-slice evaluator for material-point prediction artifacts.

This evaluator reads method-produced CSV predictions and scores the even-indexed
time steps from every manifest entry. It intentionally does not import from
method/ so any future method can be evaluated through the same artifact format.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


WORKSPACE = Path(__file__).resolve().parents[2]


def _resolve_entry_path(outputs: Path, entry_file: str) -> Path:
    path = Path(entry_file)
    if path.is_absolute():
        return path
    workspace_path = WORKSPACE / path
    if workspace_path.exists():
        return workspace_path
    return outputs / path


def _read_prediction_csv(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if not rows:
        raise ValueError(f"No rows found in {path}")

    train_rows = [row for index, row in enumerate(rows) if index % 2 == 0]
    if not train_rows:
        raise ValueError(f"No train-slice rows selected from {path}")

    targets = np.array(
        [[float(row[f"target_{i}"]) for i in range(6)] for row in train_rows],
        dtype=float,
    )
    fieldnames = set(train_rows[0].keys())
    methods: dict[str, np.ndarray] = {}
    for field in sorted(fieldnames):
        if field.startswith("target_") or not field.endswith("_0"):
            continue
        name = field[:-2]
        if all(f"{name}_{i}" in fieldnames for i in range(6)):
            methods[name] = np.array(
                [[float(row[f"{name}_{i}"]) for i in range(6)] for row in train_rows],
                dtype=float,
            )
    if not methods:
        raise ValueError(f"No method prediction columns found in {path}")
    return targets, methods


def _metrics(targets: np.ndarray, preds: np.ndarray, stress_scale: float) -> dict[str, float]:
    scale = max(float(stress_scale), 1e-12)
    norm_error = (preds - targets) / scale
    offplane = preds[:, 4:6] / scale
    return {
        "normalized_mse": float(np.mean(norm_error**2)),
        "zero_offplane_shear_rmse": float(np.sqrt(np.mean(offplane**2))),
        "max_abs_error_norm": float(np.max(np.abs(norm_error))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", type=Path, default=WORKSPACE / "outputs" / "method")
    parser.add_argument("--scores", type=Path, default=WORKSPACE / "scoring" / "scores_train.json")
    args = parser.parse_args()

    manifest_path = args.outputs / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    scores = {"experiments": {}}

    for exp_name, exp in manifest["experiments"].items():
        by_method: dict[str, list[dict[str, float]]] = {}
        for entry in exp["entries"]:
            csv_path = _resolve_entry_path(args.outputs, entry["file"])
            targets, methods = _read_prediction_csv(csv_path)
            for method_name, preds in methods.items():
                by_method.setdefault(method_name, []).append(
                    _metrics(targets, preds, float(entry["stress_scale"]))
                )

        scores["experiments"][exp_name] = {"results": {}}
        for method_name, metric_list in sorted(by_method.items()):
            averaged = {
                key: float(np.mean([metrics[key] for metrics in metric_list]))
                for key in metric_list[0]
            }
            scores["experiments"][exp_name]["results"][method_name] = averaged

    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps(scores, indent=2) + "\n")
    print(f"Wrote {args.scores}")


if __name__ == "__main__":
    main()
