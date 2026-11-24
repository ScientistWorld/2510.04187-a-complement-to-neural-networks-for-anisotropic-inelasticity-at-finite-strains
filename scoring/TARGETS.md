# Evaluation Targets

All targets are scored by `bash scripts/evaluate_test.sh` (hidden test, every
`outputs/<name>/predict.sh`) and, on visible validation histories of the same
kind, by `bash scripts/evaluate_train.sh`. All metrics are lower-is-better
log10 values; a diverged history counts with the mean error of an empty
(zero-stress) prediction, and more than half diverged counts as a failed run.

## Primary: isotropic_material_point, anisotropic_material_point, isotropic_3d_loading

Stress accuracy on unseen loading histories.

- **Metric**: `log10_stress_mse`

## Stability: all three experiments

Worst error within a history (unstable, drifting or diverging histories) and
the step-to-step response (rate dependence, oscillations).

- **Metrics**: `log10_max_abs_error`, `log10_rate_mse`

## Constraint: isotropic_material_point, anisotropic_material_point

Out-of-plane shear stresses must vanish under plane-strain loading (material
symmetry); improving accuracy must not come with spurious S13/S23.

- **Metric**: `log10_offplane_shear_rms`

## Reference (hidden test, log10_stress_mse)

| method | iso | ani | iso 3-D |
|---|---|---|---|
| constitutive_liquid | -5.50 | -5.12 | -3.89 |
| constitutive_expm | -4.33 (3 diverged) | -4.50 (1 diverged) | -5.95 |
| plain RNN baseline | -4.52 | -4.38 | -2.60 |
