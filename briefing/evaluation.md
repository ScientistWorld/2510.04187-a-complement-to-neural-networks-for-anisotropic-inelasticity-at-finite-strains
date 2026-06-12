# Evaluation

## Metrics

The primary metric is `normalized_mse`, the mean squared error over the six
stress components after dividing errors by the released maximum stress
normalization value for the material setting. Lower is better.

The constraint metric is `zero_offplane_shear_rmse`, the normalized root mean
square of the two off-plane shear predictions. Lower is better; this checks
whether the evaluated plane-strain responses avoid spurious shear components.

`max_abs_error_norm` reports the largest componentwise normalized absolute error
over the evaluated history. Lower is better and it exposes occasional unstable
steps that may be hidden by an average.

## Baselines and Targets

The benchmark target is low normalized stress error while maintaining response
constraints that should hold for the evaluated plane-strain histories. The
paper's reported material-point stress errors are in the `1e-6` to `1e-5`
range depending on material setting and comparison method. It reports stress
normalization scales of `1406.429 MPa` for isotropic data and `1014.538 MPa`
for anisotropic data.

## Evaluation Protocol

An evaluated system must write prediction artifacts in the standard output
format: a `manifest.json` file plus one CSV per material-point trajectory. Run
`scripts/evaluate.sh <output_dir>` on that artifact directory. The evaluator
reads only those prediction artifacts and the released ground-truth histories,
then writes `scoring/scores.json`; it does not import or call any submitted
solution code. The material-point benchmarks evaluate element 53, the released
held-out example, together with elements 111 and 777 as an additional
material-point sweep. Metrics are averaged across the evaluated elements for
each material setting.
