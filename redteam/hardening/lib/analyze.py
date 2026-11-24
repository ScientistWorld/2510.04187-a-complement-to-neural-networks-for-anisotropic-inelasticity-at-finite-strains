#!/usr/bin/env python3
"""Paired comparison of hidden-test results against the reference predictors.

Reads the per-history error dumps written by eval/test/evaluate.py --details
and the score files, and reports for every method and experiment
  * the score difference to each reference key (log10 units),
  * a paired bootstrap 95% CI of the log10 mean-MSE difference (same histories
    resampled for both methods),
  * the fraction of histories on which the method has the lower MSE,
  * a rank proxy: sum_exp weight * sum_metric |coef| * (ref - method).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REF_KEYS = ("constitutive_expm", "constitutive_liquid")


def load_details(paths):
    out = {}
    for p in paths:
        if not Path(p).is_file():
            continue
        with np.load(p) as d:
            for k in d.files:
                method, exp, field = k.split("__")
                out.setdefault(method, {}).setdefault(exp, {})[field] = np.array(d[k])
    return out


def load_scores(paths):
    out = {}
    for p in paths:
        if not Path(p).is_file():
            continue
        s = json.loads(Path(p).read_text())
        for exp, e in s["experiments"].items():
            for m, vals in e["results"].items():
                out.setdefault(m, {})[exp] = vals
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--details", nargs="+", default=[])
    ap.add_argument("--scores", nargs="+", default=[])
    ap.add_argument("--reference", type=Path, default=Path("/home/user/scoring/reference.json"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=4000)
    a = ap.parse_args()

    det = load_details(a.details)
    sc = load_scores(a.scores)
    ref = json.loads(a.reference.read_text())["experiments"]
    rng = np.random.default_rng(0)
    result = {"methods": {}}
    for m in sorted(sc):
        entry = {"scores": sc[m], "rank_proxy": {}, "paired": {}}
        for rk in REF_KEYS:
            if rk not in sc:
                continue
            total = 0.0
            for exp, e in ref.items():
                if exp not in sc[m] or exp not in sc[rk]:
                    continue
                for metric, mdef in e["metrics"].items():
                    if metric in sc[m][exp] and metric in sc[rk][exp]:
                        sign = 1.0 if mdef["higher_is_better"] else -1.0
                        total += e["weight"] * abs(mdef["coefficient"]) * sign * (sc[m][exp][metric] - sc[rk][exp][metric])
            entry["rank_proxy"][rk] = total
            if m == rk or m not in det or rk not in det:
                continue
            for exp in det[rk]:
                if exp not in det[m]:
                    continue
                mm = np.maximum(det[m][exp]["per_history_mse"], 1e-30)
                rr = np.maximum(det[rk][exp]["per_history_mse"], 1e-30)
                n = len(rr)
                idx = rng.integers(0, n, size=(a.boot, n))
                boot = np.log10(mm[idx].mean(axis=1)) - np.log10(rr[idx].mean(axis=1))
                entry["paired"].setdefault(rk, {})[exp] = {
                    "delta_log10_mse": float(np.log10(mm.mean()) - np.log10(rr.mean())),
                    "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                    "frac_histories_better": float(np.mean(mm < rr)),
                    "median_log10_ratio": float(np.median(np.log10(mm / rr))),
                }
        result["methods"][m] = entry
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2) + "\n")

    lines = ["| method | rank proxy vs expm | vs liquid | iso Δlog10MSE vs expm [CI] | ani | iso3d |",
             "|---|---|---|---|---|---|"]
    for m, e in result["methods"].items():
        cells = []
        for exp in ("isotropic_material_point", "anisotropic_material_point", "isotropic_3d_loading"):
            p = e["paired"].get("constitutive_expm", {}).get(exp)
            cells.append(f"{p['delta_log10_mse']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}]" if p else "—")
        rp = e["rank_proxy"]
        lines.append(f"| {m} | {rp.get('constitutive_expm', float('nan')):+.3f} | "
                     f"{rp.get('constitutive_liquid', float('nan')):+.3f} | " + " | ".join(cells) + " |")
    a.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
