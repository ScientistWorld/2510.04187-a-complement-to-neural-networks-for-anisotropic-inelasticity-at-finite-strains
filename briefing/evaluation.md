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

The paper reports stress-prediction losses on the order of `1e-6` for its
constitutive network on the isotropic material setting and evaluates two plain
recurrent baselines, an Elman-style RNN and a plain LiNN, whose losses are on
the order of `1e-5`. For the anisotropic setting, the text emphasizes stable
and physically consistent constitutive predictions despite larger shear errors,
while the plain recurrent baselines show oscillatory shear responses. It reports
stress normalization scales of `1406.429 MPa` for isotropic data and
`1014.538 MPa` for anisotropic data.

## Evaluation Protocol

Run `scripts/method.sh` to write prediction artifacts under `outputs/method/`.
Then run `scripts/evaluate.sh outputs/method`. The evaluator reads only those
artifacts and writes `scoring/scores.json`; it does not import or call
`method/`. The material-point benchmarks evaluate element 53, the released
held-out example used by the authors' evaluation scripts, together with
elements 111 and 777 as an additional material-point sweep. Metrics are
averaged across the evaluated elements for each material setting.
