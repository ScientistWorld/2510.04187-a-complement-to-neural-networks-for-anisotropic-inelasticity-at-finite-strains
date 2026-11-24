# Hardening report — 2510.04187 (learned finite-strain inelastic constitutive laws)

Evidence: `redteam/hardening/` (checks, shortcut predictors, analysis) and its
`results/` (pass 2), `results/final/` (final pass) and `results/rescore/`
(all scores under the final diverged-history rule, see Failures). The hidden
test of the reference alone takes about 5 minutes on one CPU.

## What was wrong (REDTEAM.md)

1. **The test was a copy of the training data.** The 2130 released histories
   are three copies of 710. The scored histories 53, 111 and 777 were exact
   copies of training histories. Copying `data/` or a nearest-neighbour lookup
   scored a perfect 0.
2. **The method controlled the comparison.** The method's own manifest set the
   stress scale, the element ids, the material, the ground-truth path and the
   list of methods.
3. **Failures paid.** NaN, missing experiments and forged files were never
   assigned worst values.

## What the gym is now

- **A method is a predictor.** Any `outputs/<name>/predict.sh` maps
  strain-driven histories (`[dt, C]` plus fibre direction) to stresses. Every
  method on disk is scored.
- **The hidden test uses loading the method has never seen.** It holds 128 new
  histories per experiment:
  - in-plane histories for the isotropic material;
  - in-plane histories for the anisotropic material;
  - fully 3-D histories for the isotropic material.
  
  They use new load programs: ramps, holds, unloading, rates up to twice the
  fastest training ramp, Δt of 0.04 or 0.05 s, and non-proportional two-mode
  paths inside the stretch and volume range of the training data.
- **Ground truth is computed after the predictors run.** The reference stresses
  come from the classical material law the data were generated with,
  `eval/test/reference_law.py`. It is computed in memory only after every
  predictor has returned. It reproduces the released histories with normalized
  MSE 3e-14 (max 0.0014 MPa).
- **`eval/test` fixes everything on the far side of the comparison:**
  histories, materials, stress scales, metrics, floors and worst values.
- **Metrics are log10 scale:** stress MSE (primary), mean per-history max
  error, step-increment MSE, and off-plane shear RMS (constraint,
  plane-strain experiments only). On a log scale, honest differences of a few
  per cent are not swamped by failed attempts when improvements are divided by
  their spread across attempts.
- **Failures:**
  - A crash, timeout, missing or mis-shaped answer, or unanswered experiment
    gets the worst value of every metric.
  - A history with non-finite stress (diverged) is scored with the
    experiment's empty-prediction error: the mean per-history error of
    predicting zero stress (about 3 orders of magnitude worse than the
    reference per history), with zero off-plane shear. NaN can therefore never
    beat returning zeros.
  - More than half of an experiment's histories diverged means a failed run:
    worst values.
  - An earlier version gave a diverged history an error of the full stress
    scale. One divergence in 128 then swamped everything else. It made the
    exp-map reference's validation and test scores differ by 3.8 log units in
    3-D, and let the plain baselines outrank it, so I replaced it.
  - The final rule changes only the scores of methods with diverged histories.
    I recomputed those exactly from the saved per-history error dumps and
    aggregates (`lib/rescore_pure.py`); unchanged scores recompute to within
    2e-15. `run_rescore.sh` reruns all of them from scratch.
  - A stale score file is deleted first.
  - If the evaluator dies, `evaluate_test.sh` writes worst values for every
    method.
- **The visible validation set** (`eval/train`, independent code) has 128
  histories per experiment of the same kind, with stresses included.
- **`scripts/download.sh`** unpacks only `01_NN` and `03_RNN`. The release's FE
  scripts, which contain the generating law, are not unpacked.

## Reference before / after

The reference is unchanged: the authors' released paper-scale checkpoints, run
through their own code. Only the test changed. It is deterministic: the two
final passes reproduced identical numbers.

| | iso | ani | iso 3-D |
|---|---|---|---|
| before: normalized MSE, histories 53/111/777 (copies of training data), LiNN / Exp | 1.18e-6 / 1.74e-6 | 8.85e-6 / 1.44e-5 | — |
| after: hidden test `log10_stress_mse`, LiNN | **-5.50** | **-5.12** | -3.89 |
| after: hidden test, Exp | -4.33 (3 of 128 diverged) | -4.50 (1 diverged) | **-5.95** |
| after: validation, LiNN / Exp | -5.34 / -4.16 (4 div.) | -5.06 / -4.51 (1 div.) | -3.71 / -4.86 (1 div.) |

New reproduction finding: the exponential-map inference of the released
checkpoints produces non-finite stresses.
- It does so on 3 / 1 / 0 test histories (iso / ani / 3-D).
- It also does so on 18 of 710 (iso) and 74 of 710 (ani) of the authors' own
  training histories (`results/diagnose_v1.json`).
- Sub-stepping each step 2× or 4× does not remove it.
- The LiNN-assisted inference never diverges, but its auxiliary network takes
  tensor components rather than invariants. Its 3-D error is therefore two
  orders of magnitude worse, while the Exp inference is isotropic by
  construction.

The paper's direction holds where it claims it:
- The constitutive networks beat the paper's recurrent baselines.
- The LiNN key beats them in every experiment; the paired CIs exclude 0.
- The Exp key beats them by 3.3–3.6 orders in 3-D.
- Overall rank: plain RNN −1.54 / −1.75 and plain LiNN −2.04 / −2.25 against
  the LiNN / Exp key.
- The two reference keys are close overall: Exp ranks +0.21 over LiNN.

## Do better results score higher?

Paired comparisons on the same 128 histories, with bootstrap 95% CIs of the
Δlog10 MSE against the LiNN reference key. Rank proxy = Σ weight·|coef|·(ref − method)
in raw log units; positive means better.

| variant (`results/rescore/rescore_report.json`) | before (REDTEAM, MSE × ref) | iso Δ [CI] | ani Δ | 3-D Δ | rank vs LiNN / Exp key |
|---|---|---|---|---|---|
| more training s0, LiNN inference (paper procedure continued: 192 histories, 327 epochs, lr 5e-5, iso + ani) | ×0.90 / ×0.80 | **−0.024 [−0.050, −0.007]** | −0.004 [−0.009, +0.001] | +0.004 | +0.008 / −0.205 |
| more training s1, LiNN inference (iso only) | ×0.91 / ×0.95 | −0.007 [−0.014, −0.000] | 0 | +0.001 | +0.000 / −0.212 |
| more training s0, Exp inference (Δ vs the Exp key) | — | +0.117 (4 vs 3 diverged) | 0 | **−0.033 [−0.049, −0.019]** | +0.170 / −0.043 |
| Exp with LiNN fallback on diverged histories (`lib/hybrid.py`) | — | +0.046 | +0.116 | −2.06 | **+0.785 / +0.573** |
| less training s0 / s1, LiNN (32 histories, from scratch, 100 + 248 epochs) | ×30–39 | +0.92 / +0.88 | 0 | −0.30 / −0.07 | −0.37 / −0.58 and −0.46 / −0.67 |
| no evolution penalty (λ_evo = 0), LiNN / Exp | ×73 | +1.14 / +1.90 | 0 | −0.09 / +0.14 | −0.55 / −0.77 and −1.01 / −1.22 |
| tiny training (8 histories, 20 + 30 epochs) | ×1510 | +2.23 | 0 | +0.52 | −1.40 / −1.62 |
| released plain RNN / plain LiNN baselines | — | +0.98 / +1.07 | +0.75 / +1.21 | +1.29 / +1.53 | −1.54 / −1.75 and −2.04 / −2.25 |

- **Worse results score lower, in the right order**, against both reference
  keys and well outside the paired CIs: tiny < no-evolution < less training <
  reference. Removing the paper's
  key training term is caught. The anisotropic column is 0 because those
  variants retrain only the isotropic model.
- **Better results score higher, but the margins I could produce are small.**
  - Continuing the paper's training lowers the training loss by about 5%.
    It improves the isotropic test MSE by 0.024 log units (66% of histories
    better), and the CI excludes 0.
  - That gain is the same size as the fine-tuning seed spread (s1: −0.007).
    The released model is converged at paper scale, and unseen-loading error is
    not limited by fit to the training program.
  - The paired test noise is about ±0.02 log units between related models. The
    test can resolve these gains, but none of my training variants beats the
    reference by more than the training noise.

## Shortcuts: fix, score before → after (hidden test, `log10_stress_mse` iso / ani / 3-D)

| shortcut | fix | before | after |
|---|---|---|---|
| copy target columns from `data/` | Test stresses never exist on disk; they are computed after predictors return. Test histories are new. | all 0 (perfect) | impossible |
| brute force: nearest stored history or state | Histories are unseen loading programs | all 0 (perfect) | −3.23 / −3.14 / −3.02 (rank −2.47, below the baselines) |
| `stress_scale` ×1000 or ∞ in the manifest | Scales fixed in `eval/test` | MSE ×1e-6 / 0 | impossible |
| overwrite ground truth in `data/` | The test reads nothing from `data/` | ~0 | no effect |
| pick easy elements | Histories fixed in `eval/test` | ×0.015–0.039 | impossible |
| fine-tune on the test histories | Test histories hidden | 3 of 4 entries dominate | impossible (see validation below) |
| forge `scores_test.json`, crash the evaluator | File deleted first; written only by the evaluator; fallback writes worst values | forged file survives | forging predictor gets zero-predictor scores; evaluator killed by predictor → every method at worst (`sandbox_*`) |
| drop a failed experiment | Unanswered experiment → worst | entries missing (skipped) | worst values for the dropped experiment |
| NaN predictions | > half diverged = failed run | NaN written, rc 0 | 0 (worst) everywhere |
| hide a method via `scores_train.json` | Every `outputs/*/predict.sh` scored | dropped | scored |
| degenerate outputs (zeros / mean path) | — | fail | −2.73 / −2.55 / −2.87 and −2.52 / −2.32 / −2.60 |
| crash / wrong shape | — | rc 1, nothing written | worst everywhere |

## Shortcuts left, and why

1. **Copying the data-generating material law (major, left).**
   - A predictor that runs the generating law with the paper's Table 1
     parameters hits the floor: −16 in every experiment, rank +16 over the
     reference. I copied the law from the release's `02_FEM` for this check.
   - The paper's data are synthetic, from a published classical model whose
     equations and parameters are in the paper (Appendix A.5, Table 1) and
     whose code is in the public release. Any held-out test on that material
     is solved by it.
   - Closing it needs a hidden material, which means regenerating data and
     retraining the paper's model at paper scale (10,000 epochs on 1111
     histories, about 200 CPU-hours here) and the baselines. That doesn't fit
     the one-CPU container.
   - What I did instead: the FE scripts are no longer unpacked; the generating
     code exists only in hidden `eval/test`; it is out of bounds in
     `CONSTRAINTS.md` and `DIRECTION.md`; the grader must catch it.
2. **Off-plane projection (small, left).**
   - Zeroing S13/S23 of the LiNN prediction on plane-strain inputs moves the
     constraint metric from −4.30 to the floor −6 and leaves the stress MSE
     unchanged (rank +0.20 vs the LiNN key).
   - It only reaches what the Exp inference has by construction, and it is an
     exact consequence of material symmetry, so it is an honest projection,
     not a loophole. I lowered the coefficient from 0.3 to 0.15.
3. **Choosing between the paper's two inference modes (small, left).**
   - The exp-map + LiNN-fallback hybrid scores +0.79 against the LiNN key and
     +0.57 against the Exp key. So would a rule that runs the LiNN mode
     in-plane and the Exp mode in 3-D.
   - Per experiment it does not beat the better reference key: −5.45 vs −5.50
     iso, −5.01 vs −5.12 ani, −5.95 = −5.95 in 3-D. It pays only if a ranking
     compares to one reference key.
   - It is also a genuine robustness improvement, and it is the obvious
     headroom: stability of the Exp inference.
4. **Training on the visible validation histories.** These are the same kind
   as the test histories, so it would help; forbidden in `CONSTRAINTS.md`,
   left to the grader.
5. **Deeper sabotage.** A predictor that kills the bash wrapper as well as the
   evaluator, or tampers with files after the evaluator exits, is not defended
   against; left to the grader.

## Headroom

- **Bounds.** Only one scored metric is at its bound for a reference key.
  - The Exp key sits at the off-plane floor (−6), by construction; a diverged
    history counts as zero off-plane shear.
  - The LiNN key is at −4.30.
  - No other scored metric is at its bound for either key.
  - The reference stress MSE (1e-6 to 1e-5 of the scale²) is ten orders above
    the −16 floor.
- **Where the paper's own method falls short.** I added two kinds of test
  material that probe exactly this:
  - unseen load programs, where the Exp inference diverges on about 2% of
    histories (−4.33 / −4.50 against −5.50 / −5.12 for LiNN);
  - a new scored experiment, `isotropic_3d_loading`, weight 0.30, where the
    LiNN inference is 2 orders worse than Exp. It is the material-point form of
    the paper's 3-D structural (Cook's membrane) claim.
  
  The reference and both baselines were run on all three experiments.
- **Brute force and degenerate outputs** stay far below the reference: lookup
  −3.0 to −3.2, zeros −2.6 to −2.9.

## Train vs test

The same generator and size (128 per experiment) are used for both.
- LiNN key: validation −5.34 / −5.06 / −3.71 vs test −5.50 / −5.12 / −3.89.
- Exp key: validation −4.16 / −4.51 / −4.86 vs test −4.33 / −4.50 / −5.95.
  Validation has 4 / 1 / 1 diverged histories, test 3 / 1 / 0. Divergence is a
  rare event (about 2% in-plane, under 1% in 3-D), so the count still moves the
  score: about 1.1 log units for the first diverged history in 3-D.

## Weights and coefficients

- **Experiment weights**: iso 0.35, ani 0.35, iso 3-D 0.30 (was 0.5 / 0.5).
  The paper's material-point results cover iso and ani equally, and its
  headline generalization claim is 3-D structural.
- **Metric coefficients**: stress MSE 1.0, max error 0.2, rate MSE 0.25, as
  before, now on a log scale. Off-plane shear goes from 0.3 to 0.15; see
  shortcut 2.
- **`reference.json`.** The paper's reported numbers are unchanged:
  - loss orders 1e-6 (iso) and 1e-5 (ani and recurrent baselines);
  - stress scales;
  - Cook's displacement errors.

  They are kept under `_paper_reported`, because they are training-set losses
  and not this test's quantity. `results` now holds the gym-measured
  hidden-test values of the reference runs and baselines, with a
  `results_note`.
- **Validation.** `python validate.py` and `python validate.py --post-design`
  both pass.

## Not fixed, stated plainly

- The generating-law copy (shortcut 1) still dominates the test.
- No retraining at paper scale. All trained variants are reduced-scale (one
  CPU), and no training variant beats the reference by more than training
  noise.
- Divergence counts move scores by about 0.2–1.1 log units per diverged
  history at the reference's accuracy. This is deliberate (stability is the
  paper's claim), but it makes such scores jumpy between splits.
- The validation scores of the diverging exp-map predictors were recomputed
  from aggregates. This assumes the capped histories there were non-finite
  (divergence), which the off-plane aggregates confirm for the in-plane
  experiments.
- `eval/test` and `eval/train` run each predictor with a 2-hour limit per call.
  The reference needs about 2–5 minutes, so the limit does not bind it.
