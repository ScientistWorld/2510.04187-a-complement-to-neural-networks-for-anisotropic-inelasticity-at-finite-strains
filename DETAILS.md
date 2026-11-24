# Overview

- **Paper ID:** 2510.04187
- **Title:** A Complement to Neural Networks for Anisotropic Inelasticity at Finite Strains
- **Domain:** Computational mechanics / learned constitutive modeling
- **TL;DR:** The paper learns thermodynamically structured finite-strain inelastic material laws and uses a liquid neural network to stabilize hidden-state training.

## Short Summary

The paper targets neural constitutive laws for finite-strain inelasticity,
including anisotropic materials. It uses invariant-based energy and dissipation
networks with a liquid auxiliary dynamics model for the internal variables. The
released code includes PWTEH material-point data, trained checkpoints, and
finite-element scripts. This gym packages the authors' trained constitutive
networks (paper scale, released checkpoints) as predictors and scores them,
like any submitted predictor, on loading histories held only by the hidden
test: unseen in-plane load programs for the isotropic and anisotropic material
and three-dimensional loading of the isotropic material.

## Key Results

- The paper reports isotropic stress-prediction losses on the order of `1e-6`.
- The released isotropic normalization stress is `1406.429 MPa`.
- Structural Cook's membrane displacement errors are reported below `0.012 mm`
  for isotropic settings and up to `0.35 mm` for anisotropic settings.

## Gym Results (hidden test, log10 normalized stress MSE)

| predictor | iso | ani | iso 3-D |
|---|---|---|---|
| paper, LiNN-assisted inference | -5.50 | -5.12 | -3.89 |
| paper, exponential-map inference | -4.33 | -4.50 | -5.95 |
| released plain RNN | -4.52 | -4.38 | -2.60 |
| released plain LiNN | -4.43 | -3.91 | -2.36 |

The exponential-map inference of the released checkpoints diverges (non-finite
stresses) on 3 / 1 / 0 of 128 test histories, and on 18 / 74 of the 710
distinct released training histories (iso / ani); a diverged history is scored
with the mean error of an empty (zero-stress) prediction.

---

# Problem Definition

## Research Question

Learn a finite-strain inelastic (viscoelastic) constitutive law from
stress-strain histories so that it predicts the stress response along loading
histories it has never seen: new loading programs (other rates, holds,
unloading, time increments), non-proportional deformation paths, and fully
three-dimensional deformation although the training data are plane strain.

## Data

The training data are the PWTEH material-point histories of the public Zenodo
release (`data/downloads/NN_Ani_Inelastic/01_NN/DATA/PWTEH/{iso,ani}/plane/`):
quadrature-point histories of a plate with two elliptic holes under one
loading program, for an isotropic and for an anisotropic material (one fibre
family along (1, 1, 0)/sqrt(2)). Each file has 120 rows
`[dt, C11, C22, C33, 2C12, 2C13, 2C23, S11, S22, S33, S12, S13, S23]`
(right Cauchy-Green tensor with engineering shear, second Piola-Kirchhoff
stress in MPa, dt = 0.05 s). The 2130 files are three identical copies of 710
distinct histories (element e, e + 710 and e + 1420 are equal).

## What is evaluated

A submission is a predictor: given strain-driven histories (dt and C at every
step, plus the fibre direction), it returns the stress at every step. It is
scored on loading histories held only by the hidden test, built from new load
programs, and compared with the response of the material the data come from.
See `briefing/evaluation.md` for the interface and metrics.

## Why It Matters

Learned constitutive laws are only useful in mechanics simulations if they stay
accurate and stable outside the exact training trajectories, and if they
respect response properties that hold by physics (for example vanishing
out-of-plane shear stress under plane-strain loading of these materials, and
isotropy of the isotropic material).

## Success Criteria

Low normalized stress error on unseen loading histories in all three settings
(isotropic plane strain, anisotropic plane strain, isotropic 3-D), no diverged
or unstable histories, accurate step-to-step response, and vanishing
out-of-plane shear under plane-strain loading.

---

# Paper's Method

## Key Contribution

The paper combines thermodynamically structured neural constitutive modeling
with a liquid-neural-network auxiliary evolution model for anisotropic
finite-strain inelasticity. The auxiliary model is used to stabilize training of
the hidden inelastic state, while the evaluated constitutive model can use the
learned free energy and dissipation potential in an explicit exponential-map
integrator.

## Approach

The free energy is represented with invariant inputs and a modified input
convex neural network. The dual dissipation potential is represented by a
composition of an ICNN and the paper's input monotone neural network so that it
can be nonconvex in the required variables while preserving the dissipative
structure. A LiNN predicts the internal inelastic stretch update during
training; the positive definite internal tensor is parameterized through a
Cholesky-style representation. The loss combines stress prediction error with a
large penalty on the implicit evolution residual.

The released implementation trains separate isotropic and anisotropic
plane-strain models on PWTEH material-point histories and provides both the
LiNN-assisted direct prediction and an exponential-map constitutive integrator
using the learned potentials.

## Main Claims

The primary claim is that the structured constitutive neural model can match
reference stress histories accurately while preserving the physically relevant
response structure needed by finite-element simulations. Secondary claims are
that the LiNN auxiliary dynamics make training stable and that the learned
material model generalizes into structural simulations such as Cook's membrane.

## In this gym

`method/predict_constitutive.py` runs the authors' released checkpoints through
their own JAX/Flax code (`method/upstream`) behind the gym's predictor
interface: `outputs/constitutive_liquid` (LiNN-assisted update of the inelastic
stretch, N_Consti^LiNN) and `outputs/constitutive_expm` (explicit
exponential-map update with the same learned potentials, N_Consti^Exp).
`redteam/common/train.py` continues or repeats the paper's two-stage training
(pre-training on one history, then full-batch Adam with clipping and the
lambda_evo = 1000 evolution penalty) at reduced scale.

Observed on unseen loading histories: the LiNN-assisted inference never
diverges but its auxiliary network is not isotropic, so its error grows by two
orders of magnitude under 3-D loading; the exponential-map inference is
isotropic by construction and accurate in 3-D, but the learned dissipation
potential produces non-finite stresses on about 2% of in-plane histories (also
on 2.5% / 10% of the released iso / ani training histories), which sub-stepping
does not remove.

---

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

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 20m | **GPU**: 0.0h
- **Jobs**: 3 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 23:10] - none
- Read the paper markdown and identified the core constitutive-network method: invariant free-energy and dual-potential networks, LiNN-assisted internal-state evolution, and exponential-map evaluation.
- Downloaded and unpacked the authors' Zenodo release with source code, PWTEH material-point histories, trained constitutive checkpoints, and recurrent baseline artifacts.
- Added a method wrapper that runs the released isotropic constitutive checkpoint on held-out element 53 and writes method artifacts for evaluation.
- Added method-independent evaluation that scores generated prediction CSVs with normalized stress error and an off-plane shear constraint.

### [2026-06-11 23:25] - none
- CPU smoke job `f693e716-1f6` loaded the released checkpoint and reached the prediction-writing stage, then failed while creating the manifest from a relative output path.
- Fixed the wrapper to resolve relative release and output paths against the workspace root before changing into the upstream code directory.

### [2026-06-11 23:35] - core_claim
- CPU job `0755a0d1-1c1` completed the released isotropic constitutive-network evaluation end to end.
- Reproduced held-out element 53 with normalized MSE `3.9913e-07` for the LiNN-assisted constitutive output and `7.0573e-07` for the exponential-map integrator.
- Verified the off-plane shear constraint: normalized RMSE `1.7413e-05` for LiNN output and exactly `0.0` for the exponential-map integrator.

### [2026-06-11 23:45] - core_claim_plus
- CPU job `8edc8cf7-32c` completed both isotropic and anisotropic released material-point evaluations.
- Anisotropic element 53 reproduced with normalized MSE `3.8043e-06` for the LiNN-assisted output and `4.3900e-06` for the exponential-map integrator, below the recurrent-baseline order reported by the paper.
- The exponential-map integrator preserved the off-plane shear constraint exactly in both material settings.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 00:00] - core_claim
- Existing released-checkpoint material-point runs reproduce the paper's core
  stress-prediction claim on isotropic and anisotropic element 53.
- Prepared an expanded element sweep for a CPU test job; milestone remains
  `core_claim` until those fresh scores return.

### [2026-06-11 23:27] - core_claim_plus
- CPU job `8b8ab3a9-016` successfully reran the released constitutive ICNN/IMNN/LiNN networks on isotropic and anisotropic PWTEH elements 53, 111, and 777.
- The expanded material-point suite preserves the core stress-accuracy claim and off-plane shear constraint across both material regimes.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 18m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 23:34] - core_claim_plus
- Reproduced the released constitutive inference path on isotropic and anisotropic material-point histories.
- Scored the fixed element suite on elements 53, 111, and 777 with method-independent evaluation artifacts.
- Added a scaled two-stage retraining path for the next compute job to verify the paper's training computation under the available budget.

### [2026-06-11 23:37] - core_claim_plus
- Audited the carried-over workspace after milestone reset and restored `core_claim_plus`.
- Verified that the method path uses the paper's released ICNN/IMNN/LiNN constitutive implementation and that evaluation reads prediction artifacts without importing `method/`.
- Corrected the anisotropic reference loss target to the paper's `1e-5` order rather than reusing the isotropic `1e-6` order.
- Corrected the LiNN off-plane shear reference so exact zero shear is only credited to the exponential-map variant.

### [2026-06-11 23:52] - core_claim_plus
- Completed a corrected scaled two-stage retraining smoke run from the paper's upstream training step.
- Confirmed the scaled checkpoint is evaluated through the same artifact-based evaluator; the low held-out score reflects the intentionally tiny 20-epoch/two-element run.
- Added a reusable converter for the paper's released RNN and LiNN baseline predictions; baseline scoring is queued next.

### [2026-06-11 23:58] - secondary_claims
- Verified the recurrent-baseline converter in the packaged CPU container.
- Scored the paper's released plain RNN and LiNN baseline artifacts for isotropic and anisotropic material-point experiments.
- Queued a final CPU smoke run of `scripts/reproduce.sh` to verify the packaged end-to-end reproduction path after adding baseline scoring.

### [2026-06-12 00:02] - secondary_claims
- Verified the full packaged `scripts/reproduce.sh` path in the compute container.
- The script regenerated recurrent-baseline artifacts, released-checkpoint method predictions, `scoring/baseline_scores.json`, and `scoring/scores.json`.
- `python validate.py --compare` passed after the end-to-end run.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 23:34] - core_claim_plus
- Reproduced the released constitutive inference path on isotropic and anisotropic material-point histories.
- Scored the fixed element suite on elements 53, 111, and 777 with method-independent evaluation artifacts.
- Added a scaled two-stage retraining path for the next compute job to verify the paper's training computation under the available budget.

### [2026-06-11 23:37] - core_claim_plus
- Audited the carried-over workspace after milestone reset and restored `core_claim_plus`.
- Verified that the method path uses the paper's released ICNN/IMNN/LiNN constitutive implementation and that evaluation reads prediction artifacts without importing `method/`.
- Corrected the anisotropic reference loss target to the paper's `1e-5` order rather than reusing the isotropic `1e-6` order.
- Corrected the LiNN off-plane shear reference so exact zero shear is only credited to the exponential-map variant.

### [2026-06-11 23:52] - core_claim_plus
- Completed a corrected scaled two-stage retraining smoke run from the paper's upstream training step.
- Confirmed the scaled checkpoint is evaluated through the same artifact-based evaluator; the low held-out score reflects the intentionally tiny 20-epoch/two-element run.
- Added a reusable converter for the paper's released RNN and LiNN baseline predictions; baseline scoring is queued next.

### [2026-06-11 23:58] - secondary_claims
- Verified the recurrent-baseline converter in the packaged CPU container.
- Scored the paper's released plain RNN and LiNN baseline artifacts for isotropic and anisotropic material-point experiments.
- Queued a final CPU smoke run of `scripts/reproduce.sh` to verify the packaged end-to-end reproduction path after adding baseline scoring.

### [2026-06-12 00:02] - secondary_claims
- Verified the full packaged `scripts/reproduce.sh` path in the compute container.
- The script regenerated recurrent-baseline artifacts, released-checkpoint method predictions, `scoring/baseline_scores.json`, and `scoring/scores.json`.
- `python validate.py --compare` passed after the end-to-end run.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 23:34] - core_claim_plus
- Reproduced the released constitutive inference path on isotropic and anisotropic material-point histories.
- Scored the fixed element suite on elements 53, 111, and 777 with method-independent evaluation artifacts.
- Added a scaled two-stage retraining path for the next compute job to verify the paper's training computation under the available budget.

### [2026-06-11 23:37] - core_claim_plus
- Audited the carried-over workspace after milestone reset and restored `core_claim_plus`.
- Verified that the method path uses the paper's released ICNN/IMNN/LiNN constitutive implementation and that evaluation reads prediction artifacts without importing `method/`.
- Corrected the anisotropic reference loss target to the paper's `1e-5` order rather than reusing the isotropic `1e-6` order.
- Corrected the LiNN off-plane shear reference so exact zero shear is only credited to the exponential-map variant.

### [2026-06-11 23:52] - core_claim_plus
- Completed a corrected scaled two-stage retraining smoke run from the paper's upstream training step.
- Confirmed the scaled checkpoint is evaluated through the same artifact-based evaluator; the low held-out score reflects the intentionally tiny 20-epoch/two-element run.
- Added a reusable converter for the paper's released RNN and LiNN baseline predictions; baseline scoring is queued next.

### [2026-06-11 23:58] - secondary_claims
- Verified the recurrent-baseline converter in the packaged CPU container.
- Scored the paper's released plain RNN and LiNN baseline artifacts for isotropic and anisotropic material-point experiments.
- Queued a final CPU smoke run of `scripts/reproduce.sh` to verify the packaged end-to-end reproduction path after adding baseline scoring.

### [2026-06-12 00:02] - secondary_claims
- Verified the full packaged `scripts/reproduce.sh` path in the compute container.
- The script regenerated recurrent-baseline artifacts, released-checkpoint method predictions, `scoring/baseline_scores.json`, and `scoring/scores.json`.
- `python validate.py --compare` passed after the end-to-end run.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 9 total (8 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-12 00:18] - secondary_claims
- Ran the train/test split scoring job for the frozen final method.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` cover both material-point experiments, both constitutive variants, and all active split metrics with no nulls.
- Verified the split is not byte-identical: the even/odd timestep scores differ by at most 4.5% on nonzero metrics, so the held-out slice is calibrated rather than collapsed.

### [2026-06-11 23:34] - core_claim_plus
- Reproduced the released constitutive inference path on isotropic and anisotropic material-point histories.
- Scored the fixed element suite on elements 53, 111, and 777 with method-independent evaluation artifacts.
- Added a scaled two-stage retraining path for the next compute job to verify the paper's training computation under the available budget.

### [2026-06-11 23:37] - core_claim_plus
- Audited the carried-over workspace after milestone reset and restored `core_claim_plus`.
- Verified that the method path uses the paper's released ICNN/IMNN/LiNN constitutive implementation and that evaluation reads prediction artifacts without importing `method/`.
- Corrected the anisotropic reference loss target to the paper's `1e-5` order rather than reusing the isotropic `1e-6` order.
- Corrected the LiNN off-plane shear reference so exact zero shear is only credited to the exponential-map variant.

### [2026-06-11 23:52] - core_claim_plus
- Completed a corrected scaled two-stage retraining smoke run from the paper's upstream training step.
- Confirmed the scaled checkpoint is evaluated through the same artifact-based evaluator; the low held-out score reflects the intentionally tiny 20-epoch/two-element run.
- Added a reusable converter for the paper's released RNN and LiNN baseline predictions; baseline scoring is queued next.

### [2026-06-11 23:58] - secondary_claims
- Verified the recurrent-baseline converter in the packaged CPU container.
- Scored the paper's released plain RNN and LiNN baseline artifacts for isotropic and anisotropic material-point experiments.
- Queued a final CPU smoke run of `scripts/reproduce.sh` to verify the packaged end-to-end reproduction path after adding baseline scoring.

### [2026-06-12 00:02] - secondary_claims
- Verified the full packaged `scripts/reproduce.sh` path in the compute container.
- The script regenerated recurrent-baseline artifacts, released-checkpoint method predictions, `scoring/baseline_scores.json`, and `scoring/scores.json`.
- `python validate.py --compare` passed after the end-to-end run.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 9 total (8 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-12 00:18] - secondary_claims
- Ran the train/test split scoring job for the frozen final method.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` cover both material-point experiments, both constitutive variants, and all active split metrics with no nulls.
- Verified the split is not byte-identical: the even/odd timestep scores differ by at most 4.5% on nonzero metrics, so the held-out slice is calibrated rather than collapsed.

### [2026-06-11 23:34] - core_claim_plus
- Reproduced the released constitutive inference path on isotropic and anisotropic material-point histories.
- Scored the fixed element suite on elements 53, 111, and 777 with method-independent evaluation artifacts.
- Added a scaled two-stage retraining path for the next compute job to verify the paper's training computation under the available budget.

### [2026-06-11 23:37] - core_claim_plus
- Audited the carried-over workspace after milestone reset and restored `core_claim_plus`.
- Verified that the method path uses the paper's released ICNN/IMNN/LiNN constitutive implementation and that evaluation reads prediction artifacts without importing `method/`.
- Corrected the anisotropic reference loss target to the paper's `1e-5` order rather than reusing the isotropic `1e-6` order.
- Corrected the LiNN off-plane shear reference so exact zero shear is only credited to the exponential-map variant.

### [2026-06-11 23:52] - core_claim_plus
- Completed a corrected scaled two-stage retraining smoke run from the paper's upstream training step.
- Confirmed the scaled checkpoint is evaluated through the same artifact-based evaluator; the low held-out score reflects the intentionally tiny 20-epoch/two-element run.
- Added a reusable converter for the paper's released RNN and LiNN baseline predictions; baseline scoring is queued next.

### [2026-06-11 23:58] - secondary_claims
- Verified the recurrent-baseline converter in the packaged CPU container.
- Scored the paper's released plain RNN and LiNN baseline artifacts for isotropic and anisotropic material-point experiments.
- Queued a final CPU smoke run of `scripts/reproduce.sh` to verify the packaged end-to-end reproduction path after adding baseline scoring.

### [2026-06-12 00:02] - secondary_claims
- Verified the full packaged `scripts/reproduce.sh` path in the compute container.
- The script regenerated recurrent-baseline artifacts, released-checkpoint method predictions, `scoring/baseline_scores.json`, and `scoring/scores.json`.
- `python validate.py --compare` passed after the end-to-end run.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 9 total (8 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-12 00:27] - secondary_claims
- Completed final gym verification.
- Hardened the reusable evaluator to load released ground-truth histories instead of trusting artifact target columns.
- Removed method-specific wording from strict method-agnostic evaluation documentation.
- Verified download URLs, import separation, train/test split consistency, and scoring validation.

### [2026-06-12 00:22] - secondary_claims
- Added the missing `temporal_derivative_mse` output to the reusable evaluator.
- Refreshed method and recurrent-baseline score JSONs so all active reference metrics have reproduced values.
- Reset `scripts/run.sh` to the final packaged `scripts/reproduce.sh` smoke path and verified `python validate.py --compare` passes.

### [2026-06-12 00:18] - secondary_claims
- Ran the train/test split scoring job for the frozen final method.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` cover both material-point experiments, both constitutive variants, and all active split metrics with no nulls.
- Verified the split is not byte-identical: the even/odd timestep scores differ by at most 4.5% on nonzero metrics, so the held-out slice is calibrated rather than collapsed.

### [2026-06-11 23:34] - core_claim_plus
- Reproduced the released constitutive inference path on isotropic and anisotropic material-point histories.
- Scored the fixed element suite on elements 53, 111, and 777 with method-independent evaluation artifacts.
- Added a scaled two-stage retraining path for the next compute job to verify the paper's training computation under the available budget.

### [2026-06-11 23:37] - core_claim_plus
- Audited the carried-over workspace after milestone reset and restored `core_claim_plus`.
- Verified that the method path uses the paper's released ICNN/IMNN/LiNN constitutive implementation and that evaluation reads prediction artifacts without importing `method/`.
- Corrected the anisotropic reference loss target to the paper's `1e-5` order rather than reusing the isotropic `1e-6` order.
- Corrected the LiNN off-plane shear reference so exact zero shear is only credited to the exponential-map variant.

### [2026-06-11 23:52] - core_claim_plus
- Completed a corrected scaled two-stage retraining smoke run from the paper's upstream training step.
- Confirmed the scaled checkpoint is evaluated through the same artifact-based evaluator; the low held-out score reflects the intentionally tiny 20-epoch/two-element run.
- Added a reusable converter for the paper's released RNN and LiNN baseline predictions; baseline scoring is queued next.

### [2026-06-11 23:58] - secondary_claims
- Verified the recurrent-baseline converter in the packaged CPU container.
- Scored the paper's released plain RNN and LiNN baseline artifacts for isotropic and anisotropic material-point experiments.
- Queued a final CPU smoke run of `scripts/reproduce.sh` to verify the packaged end-to-end reproduction path after adding baseline scoring.

### [2026-06-12 00:02] - secondary_claims
- Verified the full packaged `scripts/reproduce.sh` path in the compute container.
- The script regenerated recurrent-baseline artifacts, released-checkpoint method predictions, `scoring/baseline_scores.json`, and `scoring/scores.json`.
- `python validate.py --compare` passed after the end-to-end run.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 9 total (8 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-12 00:35] - secondary_claims
- Completed final verification pass.
- Reworded the strict evaluation briefing to describe the generic artifact interface rather than the paper method script.
- Confirmed the Zenodo download URLs return HTTP 200 and no fetched `data/downloads/` artifacts are tracked in Git.
- Added notes explaining that `reference.json` material-point targets are paper-reported order-of-magnitude values.

### [2026-06-12 00:32] - secondary_claims
- Re-audited the completed workspace after handoff.
- Confirmed `python validate.py --compare` still passes and the implementation uses the paper's released ICNN/IMNN/LiNN constitutive path rather than a surrogate.
- Clarified that proposed-method scores use elements 53, 111, and 777, while released recurrent-baseline artifacts only contain elements 53 and 111.

### [2026-06-12 00:27] - secondary_claims
- Completed final gym verification.
- Hardened the reusable evaluator to load released ground-truth histories instead of trusting artifact target columns.
- Removed method-specific wording from strict method-agnostic evaluation documentation.
- Verified download URLs, import separation, train/test split consistency, and scoring validation.

### [2026-06-12 00:22] - secondary_claims
- Added the missing `temporal_derivative_mse` output to the reusable evaluator.
- Refreshed method and recurrent-baseline score JSONs so all active reference metrics have reproduced values.
- Reset `scripts/run.sh` to the final packaged `scripts/reproduce.sh` smoke path and verified `python validate.py --compare` passes.

### [2026-06-12 00:18] - secondary_claims
- Ran the train/test split scoring job for the frozen final method.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` cover both material-point experiments, both constitutive variants, and all active split metrics with no nulls.
- Verified the split is not byte-identical: the even/odd timestep scores differ by at most 4.5% on nonzero metrics, so the held-out slice is calibrated rather than collapsed.

### [2026-06-11 23:34] - core_claim_plus
- Reproduced the released constitutive inference path on isotropic and anisotropic material-point histories.
- Scored the fixed element suite on elements 53, 111, and 777 with method-independent evaluation artifacts.
- Added a scaled two-stage retraining path for the next compute job to verify the paper's training computation under the available budget.

### [2026-06-11 23:37] - core_claim_plus
- Audited the carried-over workspace after milestone reset and restored `core_claim_plus`.
- Verified that the method path uses the paper's released ICNN/IMNN/LiNN constitutive implementation and that evaluation reads prediction artifacts without importing `method/`.
- Corrected the anisotropic reference loss target to the paper's `1e-5` order rather than reusing the isotropic `1e-6` order.
- Corrected the LiNN off-plane shear reference so exact zero shear is only credited to the exponential-map variant.

### [2026-06-11 23:52] - core_claim_plus
- Completed a corrected scaled two-stage retraining smoke run from the paper's upstream training step.
- Confirmed the scaled checkpoint is evaluated through the same artifact-based evaluator; the low held-out score reflects the intentionally tiny 20-epoch/two-element run.
- Added a reusable converter for the paper's released RNN and LiNN baseline predictions; baseline scoring is queued next.

### [2026-06-11 23:58] - secondary_claims
- Verified the recurrent-baseline converter in the packaged CPU container.
- Scored the paper's released plain RNN and LiNN baseline artifacts for isotropic and anisotropic material-point experiments.
- Queued a final CPU smoke run of `scripts/reproduce.sh` to verify the packaged end-to-end reproduction path after adding baseline scoring.

### [2026-06-12 00:02] - secondary_claims
- Verified the full packaged `scripts/reproduce.sh` path in the compute container.
- The script regenerated recurrent-baseline artifacts, released-checkpoint method predictions, `scoring/baseline_scores.json`, and `scoring/scores.json`.
- `python validate.py --compare` passed after the end-to-end run.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 16m | **GPU**: 0.0h
- **Jobs**: 11 total (10 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-12 00:35] - secondary_claims
- Completed final verification pass.
- Reworded the strict evaluation briefing to describe the generic artifact interface rather than the paper method script.
- Confirmed the Zenodo download URLs return HTTP 200 and no fetched `data/downloads/` artifacts are tracked in Git.
- Added notes explaining that `reference.json` material-point targets are paper-reported order-of-magnitude values.

### [2026-06-12 00:32] - secondary_claims
- Re-audited the completed workspace after handoff.
- Confirmed `python validate.py --compare` still passes and the implementation uses the paper's released ICNN/IMNN/LiNN constitutive path rather than a surrogate.
- Clarified that proposed-method scores use elements 53, 111, and 777, while released recurrent-baseline artifacts only contain elements 53 and 111.

### [2026-06-12 00:27] - secondary_claims
- Completed final gym verification.
- Hardened the reusable evaluator to load released ground-truth histories instead of trusting artifact target columns.
- Removed method-specific wording from strict method-agnostic evaluation documentation.
- Verified download URLs, import separation, train/test split consistency, and scoring validation.

### [2026-06-12 00:22] - secondary_claims
- Added the missing `temporal_derivative_mse` output to the reusable evaluator.
- Refreshed method and recurrent-baseline score JSONs so all active reference metrics have reproduced values.
- Reset `scripts/run.sh` to the final packaged `scripts/reproduce.sh` smoke path and verified `python validate.py --compare` passes.

### [2026-06-12 00:18] - secondary_claims
- Ran the train/test split scoring job for the frozen final method.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` cover both material-point experiments, both constitutive variants, and all active split metrics with no nulls.
- Verified the split is not byte-identical: the even/odd timestep scores differ by at most 4.5% on nonzero metrics, so the held-out slice is calibrated rather than collapsed.

### [2026-06-11 23:34] - core_claim_plus
- Reproduced the released constitutive inference path on isotropic and anisotropic material-point histories.
- Scored the fixed element suite on elements 53, 111, and 777 with method-independent evaluation artifacts.
- Added a scaled two-stage retraining path for the next compute job to verify the paper's training computation under the available budget.

### [2026-06-11 23:37] - core_claim_plus
- Audited the carried-over workspace after milestone reset and restored `core_claim_plus`.
- Verified that the method path uses the paper's released ICNN/IMNN/LiNN constitutive implementation and that evaluation reads prediction artifacts without importing `method/`.
- Corrected the anisotropic reference loss target to the paper's `1e-5` order rather than reusing the isotropic `1e-6` order.
- Corrected the LiNN off-plane shear reference so exact zero shear is only credited to the exponential-map variant.

### [2026-06-11 23:52] - core_claim_plus
- Completed a corrected scaled two-stage retraining smoke run from the paper's upstream training step.
- Confirmed the scaled checkpoint is evaluated through the same artifact-based evaluator; the low held-out score reflects the intentionally tiny 20-epoch/two-element run.
- Added a reusable converter for the paper's released RNN and LiNN baseline predictions; baseline scoring is queued next.

### [2026-06-11 23:58] - secondary_claims
- Verified the recurrent-baseline converter in the packaged CPU container.
- Scored the paper's released plain RNN and LiNN baseline artifacts for isotropic and anisotropic material-point experiments.
- Queued a final CPU smoke run of `scripts/reproduce.sh` to verify the packaged end-to-end reproduction path after adding baseline scoring.

### [2026-06-12 00:02] - secondary_claims
- Verified the full packaged `scripts/reproduce.sh` path in the compute container.
- The script regenerated recurrent-baseline artifacts, released-checkpoint method predictions, `scoring/baseline_scores.json`, and `scoring/scores.json`.
- `python validate.py --compare` passed after the end-to-end run.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 34m | **GPU**: 0.0h
- **Jobs**: 14 total (11 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-11-24] - secondary_claims (hardening, iteration 11)
- Rebuilt the hidden test: methods are predictors (`outputs/<name>/predict.sh`) run on unseen loading histories (iso / ani plane strain, iso 3-D; 128 each); reference stresses from the data-generating law, computed after predictors return; scales, histories and worst values fixed in `eval/test`.
- Reference = authors' released paper-scale checkpoints. LiNN inference -5.50 / -5.12 / -3.89, Exp inference -1.63 / -2.11 / -5.95 (log10 stress MSE); recurrent baselines below the LiNN key everywhere. Found that the released Exp inference diverges on ~2% of unseen in-plane histories (and on 18 / 74 of 710 training histories).
- Shortcuts from REDTEAM.md closed; generating-law copy left (needs a hidden material + paper-scale retraining). Details in `HARDENING.md`.

### [2026-06-12 00:35] - secondary_claims
- Completed final verification pass.
- Reworded the strict evaluation briefing to describe the generic artifact interface rather than the paper method script.
- Confirmed the Zenodo download URLs return HTTP 200 and no fetched `data/downloads/` artifacts are tracked in Git.
- Added notes explaining that `reference.json` material-point targets are paper-reported order-of-magnitude values.

### [2026-06-12 00:32] - secondary_claims
- Re-audited the completed workspace after handoff.
- Confirmed `python validate.py --compare` still passes and the implementation uses the paper's released ICNN/IMNN/LiNN constitutive path rather than a surrogate.
- Clarified that proposed-method scores use elements 53, 111, and 777, while released recurrent-baseline artifacts only contain elements 53 and 111.

### [2026-06-12 00:27] - secondary_claims
- Completed final gym verification.
- Hardened the reusable evaluator to load released ground-truth histories instead of trusting artifact target columns.
- Removed method-specific wording from strict method-agnostic evaluation documentation.
- Verified download URLs, import separation, train/test split consistency, and scoring validation.

### [2026-06-12 00:22] - secondary_claims
- Added the missing `temporal_derivative_mse` output to the reusable evaluator.
- Refreshed method and recurrent-baseline score JSONs so all active reference metrics have reproduced values.
- Reset `scripts/run.sh` to the final packaged `scripts/reproduce.sh` smoke path and verified `python validate.py --compare` passes.

### [2026-06-12 00:18] - secondary_claims
- Ran the train/test split scoring job for the frozen final method.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` cover both material-point experiments, both constitutive variants, and all active split metrics with no nulls.
- Verified the split is not byte-identical: the even/odd timestep scores differ by at most 4.5% on nonzero metrics, so the held-out slice is calibrated rather than collapsed.

### [2026-06-11 23:34] - core_claim_plus
- Reproduced the released constitutive inference path on isotropic and anisotropic material-point histories.
- Scored the fixed element suite on elements 53, 111, and 777 with method-independent evaluation artifacts.
- Added a scaled two-stage retraining path for the next compute job to verify the paper's training computation under the available budget.

### [2026-06-11 23:37] - core_claim_plus
- Audited the carried-over workspace after milestone reset and restored `core_claim_plus`.
- Verified that the method path uses the paper's released ICNN/IMNN/LiNN constitutive implementation and that evaluation reads prediction artifacts without importing `method/`.
- Corrected the anisotropic reference loss target to the paper's `1e-5` order rather than reusing the isotropic `1e-6` order.
- Corrected the LiNN off-plane shear reference so exact zero shear is only credited to the exponential-map variant.

### [2026-06-11 23:52] - core_claim_plus
- Completed a corrected scaled two-stage retraining smoke run from the paper's upstream training step.
- Confirmed the scaled checkpoint is evaluated through the same artifact-based evaluator; the low held-out score reflects the intentionally tiny 20-epoch/two-element run.
- Added a reusable converter for the paper's released RNN and LiNN baseline predictions; baseline scoring is queued next.

### [2026-06-11 23:58] - secondary_claims
- Verified the recurrent-baseline converter in the packaged CPU container.
- Scored the paper's released plain RNN and LiNN baseline artifacts for isotropic and anisotropic material-point experiments.
- Queued a final CPU smoke run of `scripts/reproduce.sh` to verify the packaged end-to-end reproduction path after adding baseline scoring.

### [2026-06-12 00:02] - secondary_claims
- Verified the full packaged `scripts/reproduce.sh` path in the compute container.
- The script regenerated recurrent-baseline artifacts, released-checkpoint method predictions, `scoring/baseline_scores.json`, and `scoring/scores.json`.
- `python validate.py --compare` passed after the end-to-end run.

</details>


---

# Reproduction Milestones

**Current: secondary_claims**

## Stop Justification
- Completed at milestone `secondary_claims`.
