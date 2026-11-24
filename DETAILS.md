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
finite-element scripts. This reproduction first packages the released
constitutive inference path as a reusable benchmark with method-independent
evaluation.

## Key Results

- The paper reports isotropic stress-prediction losses on the order of `1e-6`.
- The released isotropic normalization stress is `1406.429 MPa`.
- Structural Cook's membrane displacement errors are reported below `0.012 mm`
  for isotropic settings and up to `0.35 mm` for anisotropic settings.

---

# Problem Definition

## Research Question

Learn a finite-strain inelastic constitutive law from stress-strain histories so
that it can predict stresses along unseen loading paths and remain usable inside
finite-element simulations. The benchmark focuses on plane-strain perforated
plate-with-two-elliptic-holes material-point histories generated from a
classical reference model.

## Why It Matters

Accurate learned constitutive laws can reduce the manual work needed to build
material models, but they are only useful in mechanics simulations if they stay
stable and respect physically meaningful response constraints outside the exact
training trajectory.

## Success Criteria

A successful solution predicts all six stress components with low normalized
error on held-out material-point histories and preserves response constraints
that should hold for the evaluated loading condition, such as negligible
off-plane shear stress under the isotropic plane-strain setting.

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

---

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


---

# Reproduction Milestones

**Current: secondary_claims**

## Stop Justification
- Completed at milestone `secondary_claims`.
