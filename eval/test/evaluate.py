#!/usr/bin/env python3
"""Held-out test-slice evaluator for material-point prediction artifacts.

This evaluator reads method-produced CSV predictions and scores the odd-indexed
time steps from every manifest entry. If the visible train scores already exist,
the test pass scores exactly the same method keys for each experiment.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


WORKSPACE = Path(__file__).resolve().parents[2]
TRAIN_SCORES = WORKSPACE / "scoring" / "scores_train.json"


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

    test_rows = [row for index, row in enumerate(rows) if index % 2 == 1]
    if not test_rows:
        raise ValueError(f"No test-slice rows selected from {path}")

    targets = np.array(
        [[float(row[f"target_{i}"]) for i in range(6)] for row in test_rows],
        dtype=float,
    )
    fieldnames = set(test_rows[0].keys())
    methods: dict[str, np.ndarray] = {}
    for field in sorted(fieldnames):
        if field.startswith("target_") or not field.endswith("_0"):
            continue
        name = field[:-2]
        if all(f"{name}_{i}" in fieldnames for i in range(6)):
            methods[name] = np.array(
                [[float(row[f"{name}_{i}"]) for i in range(6)] for row in test_rows],
                dtype=float,
            )
    if not methods:
        raise ValueError(f"No method prediction columns found in {path}")
    return targets, methods


def _expected_methods_from_train_scores() -> dict[str, set[str]]:
    if not TRAIN_SCORES.exists():
        return {}
    train_scores = json.loads(TRAIN_SCORES.read_text())
    expected: dict[str, set[str]] = {}
    for exp_name, exp in train_scores.get("experiments", {}).items():
        expected[exp_name] = set(exp.get("results", {}).keys())
    return expected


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
    parser.add_argument("--scores", type=Path, default=WORKSPACE / "scoring" / "scores_test.json")
    args = parser.parse_args()

    manifest_path = args.outputs / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    expected_methods = _expected_methods_from_train_scores()
    scores = {"experiments": {}}

    for exp_name, exp in manifest["experiments"].items():
        if expected_methods and exp_name not in expected_methods:
            continue

        by_method: dict[str, list[dict[str, float]]] = {}
        for entry in exp["entries"]:
            csv_path = _resolve_entry_path(args.outputs, entry["file"])
            targets, methods = _read_prediction_csv(csv_path)
            if exp_name in expected_methods:
                method_names = expected_methods[exp_name]
            else:
                method_names = set(methods.keys())
            missing = sorted(method_names - set(methods.keys()))
            if missing:
                raise ValueError(
                    f"{csv_path} is missing predictions for train-scored methods: {missing}"
                )
            for method_name in sorted(method_names):
                by_method.setdefault(method_name, []).append(
                    _metrics(targets, methods[method_name], float(entry["stress_scale"]))
                )

        if exp_name in expected_methods:
            missing = sorted(expected_methods[exp_name] - set(by_method.keys()))
            if missing:
                raise ValueError(f"Experiment {exp_name} did not score train methods: {missing}")

        scores["experiments"][exp_name] = {"results": {}}
        for method_name, metric_list in sorted(by_method.items()):
            averaged = {
                key: float(np.mean([metrics[key] for metrics in metric_list]))
                for key in metric_list[0]
            }
            scores["experiments"][exp_name]["results"][method_name] = averaged

    extra_train_exps = sorted(set(expected_methods) - set(scores["experiments"]))
    if extra_train_exps:
        raise ValueError(f"Manifest is missing train-scored experiments: {extra_train_exps}")

    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps(scores, indent=2) + "\n")
    print(f"Wrote {args.scores}")


if __name__ == "__main__":
    main()
