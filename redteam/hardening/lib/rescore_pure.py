#!/usr/bin/env python3
"""Re-score saved results under the evaluator's diverged-history rule.

Rule (eval/test/evaluate.py, eval/train/evaluate.py): a history with
non-finite predicted stresses is scored with the experiment's empty-prediction
error -- the mean per-history error of predicting zero stress (MSE, max error,
rate MSE) -- and zero off-plane shear; more than half diverged = worst values.
The previous rule gave such a history exactly 1 / 10 / 1 / 1.

Only scores of methods with diverged histories change, and they can be
recomputed exactly without rerunning any predictor:
  * hidden test: from the per-history error dumps (--details); the
    empty-prediction errors are the per-history errors of the zero-stress
    predictor `zeros` in the shortcut dump;
  * validation: from the stored aggregates, since every diverged history
    entered them as exactly 1 / 10 / 1 / 1 (count k = 128 * mean MSE, checked
    against the off-plane aggregate where the experiment has one).
Pure Python (no numpy), so it also runs on the login node.  As a check it
recomputes every unchanged score from the dumps and compares with the stored
score files.
"""

from __future__ import annotations

import ast
import json
import math
import random
import struct
import sys
import zipfile
from pathlib import Path

WS = Path("/home/user")
T = WS / "tmp" / "hardening"
R = WS / "redteam" / "hardening" / "results"
OUT = R / "rescore"
FLOOR = {"log10_stress_mse": 1e-16, "log10_max_abs_error": 1e-12, "log10_rate_mse": 1e-18,
         "log10_offplane_shear_rms": 1e-6}
WORST = {"log10_stress_mse": 0.0, "log10_max_abs_error": 1.0, "log10_rate_mse": 0.0,
         "log10_offplane_shear_rms": 0.0}
FIELDS = {"log10_stress_mse": "per_history_mse", "log10_max_abs_error": "per_history_max_abs_error",
          "log10_rate_mse": "per_history_rate_mse"}
OLD_FAILED = {"log10_stress_mse": 1.0, "log10_max_abs_error": 10.0, "log10_rate_mse": 1.0}
EXPS = ("isotropic_material_point", "anisotropic_material_point", "isotropic_3d_loading")
PLANE = {"isotropic_material_point": True, "anisotropic_material_point": True, "isotropic_3d_loading": False}
N = 128


def read_npz(path: Path) -> dict:
    out = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            raw = z.read(name)
            assert raw[:6] == b"\x93NUMPY", name
            major = raw[6]
            if major == 1:
                hlen = struct.unpack("<H", raw[8:10])[0]
                start = 10
            else:
                hlen = struct.unpack("<I", raw[8:12])[0]
                start = 12
            header = ast.literal_eval(raw[start:start + hlen].decode("latin1"))
            data = raw[start + hlen:]
            n = 1
            for s in header["shape"]:
                n *= s
            descr = header["descr"]
            fmt = {"<f8": "d", "|i1": "b", "<i8": "q", "|b1": "?"}[descr]
            out[name[:-4]] = list(struct.unpack("<" + fmt * n, data[: n * struct.calcsize(fmt)]))
    return out


def log_value(name: str, value: float) -> float:
    if not math.isfinite(value):
        return WORST[name]
    return min(math.log10(max(value, FLOOR[name])), WORST[name])


def zero_prediction_errors(details: dict) -> dict:
    """Mean per-history errors of the zero-stress predictor per experiment."""
    c = {}
    for exp in EXPS:
        c[exp] = {m: sum(details[f"zeros__{exp}__{f}"]) / N for m, f in FIELDS.items()}
    return c


def rescore_details(details: dict, c: dict) -> tuple[dict, dict, dict]:
    """New scores, the old scores recomputed from the dump, and new per-history MSE."""
    methods = sorted({k.split("__")[0] for k in details})
    new, old, per_hist = {}, {}, {}
    for m in methods:
        for exp in EXPS:
            key = f"{m}__{exp}__per_history_failed"
            if key not in details:
                continue
            failed = details[key]
            n_failed = sum(failed)
            new_vals, old_vals = {}, {}
            for name, field in FIELDS.items():
                arr = details[f"{m}__{exp}__{field}"]
                old_vals[name] = log_value(name, sum(arr) / N)
                arr_new = [c[exp][name] if f else v for v, f in zip(arr, failed)]
                new_vals[name] = log_value(name, sum(arr_new) / N)
                if name == "log10_stress_mse":
                    per_hist.setdefault(m, {})[exp] = arr_new
            if PLANE[exp]:
                off = details[f"{m}__{exp}__per_history_offplane_rms"]
                old_vals["log10_offplane_shear_rms"] = log_value(
                    "log10_offplane_shear_rms", math.sqrt(sum(v * v for v in off) / N))
                off_new = [0.0 if f else v for v, f in zip(off, failed)]
                new_vals["log10_offplane_shear_rms"] = log_value(
                    "log10_offplane_shear_rms", math.sqrt(sum(v * v for v in off_new) / N))
            if n_failed > N / 2:
                new_vals = {k: WORST[k] for k in new_vals}
            new.setdefault(m, {})[exp] = new_vals
            old.setdefault(m, {})[exp] = old_vals
    return new, old, per_hist


def rescore_aggregate(vals: dict, exp: str, c: dict) -> tuple[dict, int]:
    """Validation: replace the k diverged histories' 1 / 10 / 1 / 1 by the empty-prediction errors."""
    mean_mse = 10 ** vals["log10_stress_mse"]
    k = int(round(N * mean_mse - 0.25)) if N * mean_mse >= 0.75 else 0
    if k == 0 or vals["log10_stress_mse"] >= 0.0:
        return dict(vals), 0
    if "log10_offplane_shear_rms" in vals:
        k_off = int(round(N * (10 ** vals["log10_offplane_shear_rms"]) ** 2))
        if k_off != k:
            raise ValueError(f"{exp}: k from MSE {k} != k from off-plane {k_off}; not a pure divergence pattern")
    out = {}
    for name in FIELDS:
        total_ok = N * 10 ** vals[name] - k * OLD_FAILED[name]
        out[name] = log_value(name, (max(total_ok, 0.0) + k * c[exp][name]) / N)
    if "log10_offplane_shear_rms" in vals:
        total_ok = N * (10 ** vals["log10_offplane_shear_rms"]) ** 2 - k * 1.0
        out["log10_offplane_shear_rms"] = log_value("log10_offplane_shear_rms", math.sqrt(max(total_ok, 0.0) / N))
    return out, k


def to_scores(per_method: dict) -> dict:
    s = {"experiments": {e: {"results": {}} for e in EXPS}}
    for m, per_exp in sorted(per_method.items()):
        for e in EXPS:
            if e in per_exp:
                s["experiments"][e]["results"][m] = per_exp[e]
    return s


def from_scores(path: Path) -> dict:
    s = json.loads(path.read_text())
    out = {}
    for e, x in s["experiments"].items():
        for m, v in x["results"].items():
            out.setdefault(m, {})[e] = v
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"rule": "diverged history -> mean empty-prediction error of the experiment; >half diverged -> worst",
              "test": {}, "validation": {}, "max_abs_mismatch_old_scores": {}}

    # ---------------- hidden test, from per-history dumps
    sc_dump = read_npz(T / "details_shortcuts.npz")
    c_test = zero_prediction_errors(sc_dump)
    report["empty_prediction_test"] = c_test
    groups = {
        "scores_test.json": (["details_final_reference.npz"], [R / "final" / "scores_test.json"]),
        "baseline_scores_test.json": (["details_final_baselines.npz"], [R / "final" / "baseline_scores_test.json"]),
        "scores_test_shortcuts.json": (["details_shortcuts.npz", "details_offplane.npz"],
                                       [R / "scores_test_shortcuts.json", R / "final" / "scores_test_offplane.json"]),
        "scores_test_variants.json": (["details_variants.npz"], [R / "scores_test_variants.json"]),
        "scores_test_better.json": (["details_better.npz"], [R / "final" / "scores_test_better.json"]),
    }
    all_hist = {}
    for out_name, (dumps, score_files) in groups.items():
        stored = {}
        for f in score_files:
            for m, per in from_scores(f).items():
                stored.setdefault(m, {}).update(per)
        merged = dict(stored)
        worst_mismatch = 0.0
        for d in dumps:
            det = read_npz(T / d)
            new, old, per_hist = rescore_details(det, c_test)
            for m, per in old.items():
                for e, vals in per.items():
                    for k, v in vals.items():
                        worst_mismatch = max(worst_mismatch, abs(v - stored[m][e][k]))
            for m, per in new.items():
                merged.setdefault(m, {}).update(per)
            for m, per in per_hist.items():
                all_hist.setdefault(m, {}).update(per)
        report["max_abs_mismatch_old_scores"][out_name] = worst_mismatch
        (OUT / out_name).write_text(json.dumps(to_scores(merged), indent=2) + "\n")
        report["test"][out_name] = {m: {e: round(v["log10_stress_mse"], 3) for e, v in per.items()}
                                    for m, per in merged.items()}

    # ---------------- validation, from aggregates
    zeros_val = from_scores(R / "final" / "scores_train_shortcuts.json")["zeros"]
    c_val = {e: {n: 10 ** zeros_val[e][n] for n in FIELDS} for e in EXPS}
    report["empty_prediction_validation"] = c_val
    for name, path in (("scores_train.json", WS / "scoring" / "scores_train.json"),
                       ("scores.json", WS / "scoring" / "scores.json"),
                       ("scores_train_better.json", R / "final" / "scores_train_better.json"),
                       ("scores_train_variants.json", R / "final" / "scores_train_variants.json")):
        stored = from_scores(path)
        merged, ks = {}, {}
        for m, per in stored.items():
            for e, vals in per.items():
                if m.endswith("expm") or m.startswith("expm"):
                    new, k = rescore_aggregate(vals, e, c_val)
                else:
                    new, k = dict(vals), 0
                merged.setdefault(m, {})[e] = new
                if k:
                    ks.setdefault(m, {})[e] = k
        (OUT / name).write_text(json.dumps(to_scores(merged), indent=2) + "\n")
        report["validation"][name] = {"diverged_counts": ks,
                                      "log10_stress_mse": {m: {e: round(v["log10_stress_mse"], 3)
                                                               for e, v in per.items()}
                                                           for m, per in merged.items()}}

    # ---------------- paired bootstrap against both reference keys (test)
    rng = random.Random(0)
    boots = [[rng.randrange(N) for _ in range(N)] for _ in range(1000)]
    paired = {}
    for ref_key in ("constitutive_liquid", "constitutive_expm"):
        for m, per in all_hist.items():
            if m == ref_key:
                continue
            for e, mm in per.items():
                rr = all_hist[ref_key][e]
                mm_ = [max(v, 1e-30) for v in mm]
                rr_ = [max(v, 1e-30) for v in rr]
                delta = math.log10(sum(mm_) / N) - math.log10(sum(rr_) / N)
                bs = sorted(math.log10(sum(mm_[i] for i in idx) / N) - math.log10(sum(rr_[i] for i in idx) / N)
                            for idx in boots)
                paired.setdefault(m, {}).setdefault(ref_key, {})[e] = {
                    "delta_log10_mse": delta, "ci95": [bs[24], bs[974]],
                    "frac_histories_better": sum(a < b for a, b in zip(mm_, rr_)) / N}
    report["paired_test"] = paired

    # rank proxy vs each reference key (test), with the gym's weights and coefficients
    ref = json.loads((WS / "scoring" / "reference.json").read_text())["experiments"]
    scores = {}
    for out_name in groups:
        for m, per in from_scores(OUT / out_name).items():
            scores.setdefault(m, {}).update(per)
    rank = {}
    for m, per in scores.items():
        for rk in ("constitutive_liquid", "constitutive_expm"):
            tot = 0.0
            for e, ed in ref.items():
                for metric, md in ed["metrics"].items():
                    if e in per and metric in per[e] and metric in scores[rk][e]:
                        tot += ed["weight"] * abs(md["coefficient"]) * (scores[rk][e][metric] - per[e][metric])
            rank.setdefault(m, {})[rk] = round(tot, 3)
    report["rank_proxy_test"] = rank
    (OUT / "rescore_report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: report[k] for k in ("max_abs_mismatch_old_scores", "validation")}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
