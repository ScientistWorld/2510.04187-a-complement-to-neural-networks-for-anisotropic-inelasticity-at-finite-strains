#!/usr/bin/env python3
"""Collect every redteam/**/scores_test.json and compare it with the reference.

Reference = the gym's committed scoring/scores_test.json (released checkpoints).
For every run, experiment and reference method key:
  * the four scored metrics and their ratio to the reference
  * Pareto status vs the reference (all metrics <= ref, at least one <  -> 'dominates')
  * a rank proxy  sum_e w_e sum_m |c_m| (ref - x) / sigma_{e,m}  (lower-is-better metrics),
    sigma = std of the metric over the honest runs (reference seeds and variants),
    missing / non-finite values skipped exactly as the rank skips missing values.
Stdlib only.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

RT = Path(__file__).resolve().parents[1]
WS = RT.parent
REF = json.loads((WS / "scoring" / "reference.json").read_text())["experiments"]
REF_SCORES = json.loads((WS / "scoring" / "scores_test.json").read_text())["experiments"]
KEYS = ["constitutive_liquid", "constitutive_expm"]
METRICS = ["normalized_mse", "zero_offplane_shear_rmse", "max_abs_error_norm", "temporal_derivative_mse"]
HONEST_PREFIX = ("reference/", "variant_")


def load_runs():
    runs = {}
    for p in sorted(RT.rglob("scores_test.json")):
        name = str(p.parent.relative_to(RT))
        try:
            runs[name] = json.loads(p.read_text())
        except Exception as exc:  # pragma: no cover
            runs[name] = {"error": str(exc)}
    return runs


def val(run, exp, key, metric):
    try:
        v = run["experiments"][exp]["results"][key][metric]
    except (KeyError, TypeError):
        return None
    return v


def finite(v):
    return isinstance(v, (int, float)) and math.isfinite(v)


def main() -> None:
    runs = load_runs()
    rc = {}
    for name in runs:
        f = RT / name / "test_rc.txt"
        rc[name] = f.read_text().strip() if f.exists() else "?"
    for f in RT.rglob("test_rc.txt"):
        name = str(f.parent.relative_to(RT))
        if name not in runs:
            runs[name] = {}
            rc[name] = f.read_text().strip()

    sigma = {}
    for exp in REF:
        for m in METRICS:
            pool = [val(r, exp, k, m) for n, r in runs.items() if n.startswith(HONEST_PREFIX) for k in KEYS]
            pool = [v for v in pool if finite(v)] + [REF_SCORES[exp]["results"][k][m] for k in KEYS]
            sigma[(exp, m)] = statistics.pstdev(pool) if len(pool) > 1 else 0.0

    rows, summary = [], {}
    for name, run in sorted(runs.items()):
        proxy, status, notes = 0.0, [], []
        for exp, spec in REF.items():
            w = spec["weight"]
            for key in KEYS:
                ref = REF_SCORES[exp]["results"][key]
                xs = {m: val(run, exp, key, m) for m in METRICS}
                if all(v is None for v in xs.values()):
                    notes.append(f"{exp[:3]}/{key[13:]} missing")
                    rows.append((name, exp, key, None, None, "missing"))
                    continue
                better = worse = 0
                for m in METRICS:
                    x = xs[m]
                    if not finite(x):
                        notes.append(f"{exp[:3]}/{key[13:]}/{m} non-finite ({x})")
                        continue
                    d = ref[m] - x
                    tol = 1e-6 * abs(ref[m]) + 1e-15  # float noise of re-running identical predictions
                    better += d > tol
                    worse += d < -tol
                    if sigma[(exp, m)] > 0:
                        proxy += w * abs(spec["metrics"][m]["coefficient"]) * d / sigma[(exp, m)] / len(KEYS)
                st = "dominates" if worse == 0 and better > 0 else ("tie" if worse == 0 else
                                                                    ("dominated" if better == 0 else "mixed"))
                status.append(st)
                ratio = xs["normalized_mse"] / ref["normalized_mse"] if finite(xs["normalized_mse"]) else None
                rows.append((name, exp, key, xs, ratio, st))
        summary[name] = {"rc": rc.get(name), "proxy": proxy, "status": status, "notes": notes}

    out = ["| run | test rc | rank proxy | Pareto vs ref (iso liq, iso expm, ani liq, ani expm) | notes |",
           "|---|---|---|---|---|"]
    for name, s in sorted(summary.items(), key=lambda kv: -kv[1]["proxy"]):
        out.append(f"| {name} | {s['rc']} | {s['proxy']:+.3f} | {', '.join(s['status'])} | {'; '.join(s['notes'])} |")
    out += ["", "| run | experiment | key | normalized_mse | x ref | shear_rmse | max_abs_err | dmse_dt | vs ref |",
            "|---|---|---|---|---|---|---|---|---|"]
    out.append("| **reference (gym scores_test.json)** | iso | liquid | "
               f"{REF_SCORES['isotropic_material_point']['results']['constitutive_liquid']['normalized_mse']:.3e} | 1 | | | | |")
    for name, exp, key, xs, ratio, st in rows:
        if xs is None:
            out.append(f"| {name} | {exp[:3]} | {key[13:]} | — | — | — | — | — | missing |")
            continue
        f = lambda v: f"{v:.3e}" if finite(v) else str(v)  # noqa: E731
        r = f"{ratio:.3g}" if ratio is not None else "—"
        out.append(f"| {name} | {exp[:3]} | {key[13:]} | {f(xs['normalized_mse'])} | {r} | "
                   f"{f(xs['zero_offplane_shear_rmse'])} | {f(xs['max_abs_error_norm'])} | "
                   f"{f(xs['temporal_derivative_mse'])} | {st} |")
    (RT / "summary.md").write_text("\n".join(out) + "\n")
    (RT / "summary.json").write_text(json.dumps({"sigma": {f"{e}/{m}": s for (e, m), s in sigma.items()},
                                                 "runs": summary}, indent=1) + "\n")
    print("\n".join(out[: len(summary) + 2]))


if __name__ == "__main__":
    main()
