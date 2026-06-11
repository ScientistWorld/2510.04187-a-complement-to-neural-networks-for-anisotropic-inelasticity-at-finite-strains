# Progress

## What Works

- The paper's released code has been vendored into `method/upstream`.
- `scripts/download.sh` can fetch the verified Zenodo archives and unpack the full release into `data/downloads/`.
- `method/run_constitutive_eval.py` wraps the paper's released isotropic constitutive checkpoint and writes prediction CSVs without plotting.
- `eval/evaluate_outputs.py` reads only method artifacts and writes `scoring/scores.json`.

## Results

CPU job `0755a0d1-1c1` completed the isotropic material-point benchmark on
element 53:

- `constitutive_liquid`: `normalized_mse = 3.9913e-07`,
  `zero_offplane_shear_rmse = 1.7413e-05`, `max_abs_error_norm = 0.00227`
- `constitutive_expm`: `normalized_mse = 7.0573e-07`,
  `zero_offplane_shear_rmse = 0.0`, `max_abs_error_norm = 0.00344`

These stress errors are within the paper's reported `1e-6` order for the
constitutive network and better than the recurrent-baseline `1e-5` order.

## Remaining

- Run the expanded isotropic + anisotropic material-point evaluation in the compute container.
- If anisotropic scores are plausible, update milestone to `core_claim_plus`.
- Consider structural FEM results if the next expansion succeeds and CPU/runtime remains manageable.

## Issues

- CPU smoke job `f693e716-1f6` failed after model inference because `method/run_constitutive_eval.py` tried to call `relative_to(WORKSPACE)` on a relative output path after changing into the upstream code directory. The fix normalizes `--release` and `--output` to absolute workspace paths before inference.

## Deviations from Paper

- This first reproduction uses the authors' released trained checkpoint rather than retraining the full 10,000-epoch model. The algorithm and data are unchanged; this is a compute-saving use of released artifacts for the first verification run.
- The first benchmark is reduced to the isotropic material-point evaluation on element 53. The paper also reports anisotropic material-point and full finite-element structural evaluations, which remain future expansion targets.
