# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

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

## Stop Justification
- Completed at milestone `secondary_claims`.
