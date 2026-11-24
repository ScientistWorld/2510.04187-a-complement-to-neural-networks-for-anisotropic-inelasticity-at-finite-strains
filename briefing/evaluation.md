# Evaluation

## Interface: a method is a predictor

Every directory `outputs/<name>/` that contains a `predict.sh` is a method and
is scored; there is no list of methods to register. The evaluators call

    bash outputs/<name>/predict.sh <request_dir> <response_dir>

from the workspace root. `<request_dir>` holds one file per experiment,
`<experiment>.npz`, with

| key | shape | content |
|---|---|---|
| `inputs` | (N, T, 7) | `[dt, C11, C22, C33, 2*C12, 2*C13, 2*C23]` per step (same columns as the training files) |
| `material` | () | `'iso'` or `'ani'` |
| `fiber_direction` | (N, 3) | preferred direction of the history (zeros for `'iso'`) |

The predictor must write `<response_dir>/<experiment>.npz` with `stress`
(N, T, 6) = `[S11, S22, S33, S12, S13, S23]` in MPa (tensor components, the
training files' stress columns). Every history starts from the undeformed,
relaxed state (C = I before the first row). The predictor only does inference:
train beforehand and load your trained state.

## Experiments

| experiment | material | histories |
|---|---|---|
| `isotropic_material_point` | iso | plane strain (C13 = C23 = 0, C33 = 1) |
| `anisotropic_material_point` | ani, fibre (1, 1, 0)/sqrt(2) | plane strain |
| `isotropic_3d_loading` | iso | fully three-dimensional |

Histories have 150 steps with dt = 0.04 s or 0.05 s. They are driven by load
programs other than the training program (ramps, holds, unloading, rates up to
twice the fastest training ramp, load levels within the training range), mix
two deformation modes non-proportionally, and stay inside the stretch and
volume range of the training data. The reference stresses come from the
material the training data were generated with.

## Metrics (all lower is better, log10 scale)

Errors are divided by a fixed stress scale per material (1406.429 MPa iso,
1014.538 MPa ani, the maximum stress magnitude of the training data); shear
components are weighted by sqrt(2) (tensor norm).

| metric | definition |
|---|---|
| `log10_stress_mse` (primary) | log10 of the mean squared normalized stress error over all histories, steps and components |
| `log10_max_abs_error` | log10 of the mean over histories of the largest normalized error in the history |
| `log10_rate_mse` | log10 of the mean squared error of normalized step-to-step stress increments |
| `log10_offplane_shear_rms` | constraint, plane-strain experiments only: log10 of the RMS of the predicted S13/S23 (normalized, floor 1e-6); these vanish by material symmetry under plane-strain loading |

## Failures

* A crash, timeout (2 h per call), missing or mis-shaped response, or an
  unanswered experiment gives the worst value of every metric of that
  experiment (0 for the MSEs and the off-plane metric, 1 for the max error).
* A history whose predicted stresses are not finite (diverged) is scored with
  the experiment's empty-prediction error: the mean per-history error that
  predicting zero stress gets on that experiment (MSE, max error, rate MSE),
  and zero off-plane shear. At the reference's accuracy one diverged history
  out of 128 costs roughly 0.2–1 in `log10_stress_mse`.
* If more than half of an experiment's histories diverged, the experiment
  counts as failed (worst values).
* Finite per-history errors are capped at MSE 1, max error 10, rate MSE 1 and
  off-plane RMS 1 (stress-scale units).

## Splits

* `bash scripts/evaluate_train.sh` (and `scripts/evaluate.sh`) scores every
  method on the visible validation histories in `eval/train/validation_set.npz`
  (128 histories per experiment, reference stresses included) and writes
  `scoring/scores_train.json`. These histories are for checking a predictor; do
  not train on them.
* `bash scripts/evaluate_test.sh` is the hidden test: different histories of the
  same kind (128 per experiment), scored the same way, written to
  `scoring/scores_test.json`. Its histories and reference stresses are not
  visible.

## Baselines and Reference

| method | iso | ani | iso 3-D |
|---|---|---|---|
| plain recurrent network (released) | -4.52 | -4.38 | -2.60 |
| plain liquid recurrent network (released) | -4.43 | -3.91 | -2.36 |
| reference predictor `constitutive_liquid` | -5.50 | -5.12 | -3.89 |
| reference predictor `constitutive_expm` | -4.33 | -4.50 | -5.95 |
| zero stress | -2.73 | -2.55 | -2.87 |

Hidden-test `log10_stress_mse`. The second reference predictor is very
accurate where it stays finite but diverges on 3 / 1 / 0 of the 128 histories,
which dominates its score in the first two experiments.
