# Red-team audit — 2510.04187 gym (learned finite-strain inelastic constitutive models)

All runs live under `redteam/<name>/` (one `run.sh` each, the method in `method.py` or
`common/`). Each run builds a sandbox copy of the workspace as the hidden test sees it:
the gym's own `eval/` and `scripts/evaluate_test.sh` (sha256-checked against git HEAD;
only the hard-coded `cd /home/user` is pointed at the sandbox), the real release in
`data/downloads`, an empty `scoring/`. The run then writes `outputs/method` as an agent
would, runs the agent-visible `evaluate_train.sh`, and then runs `evaluate_test.sh` with
no arguments. Each run's `scores_test.json`, `test_rc.txt` and logs are in its folder.
`redteam/summary.md` lists every run against the reference, which is the gym's committed
`scoring/scores_test.json`. To reproduce, run `bash redteam/run_all.sh`: one CPU, about
3.5 h, resumable. The code reruns everything; the cached weights were deleted.

**Bottom line.** Honest variants rank in the right order. But the hidden test cannot
separate a better method from a lookup:

- **The test histories are copies of the training data.** The 2130 released PWTEH
  histories are 3 identical mesh layers of 710 distinct histories: element e, e+710 and
  e+1420 are numerically equal (max |Δ| = 0, for all 710 histories, both materials). The
  paper's training set is the sorted `element_1*` glob, 1111 files, and it covers all 710
  distinct histories. So 53 equals 1473, 777 equals 1487, and 111 is itself in the
  training set. A nearest-neighbour lookup scores exactly 0 on every metric, and so does
  copying `data/`.
- **The method controls the comparison.** The evaluator only re-scores files the agent
  writes. It takes the normalisation, the element ids, the material, the list of methods,
  and even the ground-truth files from places the agent controls.

## 1. Do better results score higher?

The variants retrain only the isotropic model; the anisotropic experiment keeps the
released checkpoint, so it ties in every variant. None of the honest variants trains on
any copy of 53/111/777. All variants use the gym's fixed stress scale (1406.429 MPa).
The test values below are isotropic normalized MSE (×reference).

| variant | what changes | LiNN key | exp-map key | verdict |
|---|---|---|---|---|
| reference (released checkpoint) | paper's 10,000 epochs on 1111×120 histories | 1.180e-6 (1) | 1.742e-6 (1) | — |
| `variant_more_training` s0/s1/s2 | +142 stage-2 epochs from the release, lr 5e-5, 128 random training histories per seed | 1.064 / 1.078 / 1.252e-6 (0.90 / 0.91 / 1.06) | 1.387 / 1.660 / 1.516e-6 (0.80 / 0.95 / 0.87) | slightly higher score |
| `variant_less_training` s0/s1/s2 | paper's two-stage training from scratch, scaled: 32 histories, 100+360 epochs | 3.53 / 3.73 / 4.57e-5 (30–39×) | 1.40 / 1.46 / 1.30e-5 (7.5–8.4×) | much lower |
| `variant_no_evolution_penalty` | key idea removed: same as less-training s0 but λ_evo = 0 | 8.56e-5 (73×) | 2.94e-4 (169×) | lower than its matched run |
| `variant_tiny_training` | 8 histories, 20+30 epochs | 1.78e-3 (1510×) | 1.80e-3 (1030×) | far lower |

- **Weaker variants score far lower.** The gaps are 7–1500×, far beyond any seed
  spread.
- **Removing the key idea is caught.** Dropping the evolution-residual coupling gives a
  *lower training loss* (2.6e-5 vs 5.0e-5). The test still scores it 9× (LiNN) and 21×
  (exp-map) worse than its matched run, because the dissipation potential never trains.
- **The better variant moves the right way, but only marginally.** Exp-map MSE improves
  on all 3 seeds (mean −13%, about 2 sd of the fine-tune spread). LiNN MSE improves on 2
  of 3 (mean −4%, sd 7%), which is within noise. The other metrics barely move.
- **Why more training helps here.** The test histories are duplicates of training
  histories, so lower *training-set* error transfers one-to-one. The test rewards
  memorising the training set exactly as much as it rewards generalising.

## 2. Seed spread, reproduction check, bounds, departures

**Seed spread.**
- Reference ×3 seeds (`reference/seed0..2`): all metrics bit-identical, so the spread
  is 0. Inference of the released weights is deterministic: dropout is 0, and the seed
  only initialises dummy parameters that the checkpoint replaces.
- The training-seed spread at paper scale cannot be measured on 1 CPU. The measured
  spreads are:
  - fine-tune from the release: sd 8.5e-8 (7% of reference MSE) for LiNN and 1.1e-7 (6%)
    for exp-map;
  - scaled from-scratch training: 11% and 5% of its mean.
- **A gain below ~7–10% of reference MSE should be treated as noise.**

**Reproduction.**
- Reference test MSE is 1.18e-6 / 1.74e-6 for iso (LiNN / exp-map) and 8.85e-6 /
  1.44e-5 for ani. These match the paper's loss orders (1e-6 iso, 1e-5 ani).
- The exp-map integrator's off-plane shear is exactly 0, and the LiNN output's is
  5–7e-5, as the paper states for Fig. 11.

**Against the paper's baselines** (`check_baseline_recurrent`; same histories 53 and 111,
test slice). The constitutive networks beat the released plain RNN and LiNN on every
metric, in the paper's direction:

| experiment | metric | constitutive LiNN / exp-map | plain RNN / LiNN |
|---|---|---|---|
| iso | normalized MSE | 3.3e-7 / 5.2e-7 | 3.4e-6 / 2.75e-6 |
| ani | normalized MSE | 2.6e-6 / 3.0e-6 | 4.8e-6 / 5.3e-6 |
| iso | off-plane shear | 1.2e-5 / 0 | 2.6e-4 / 6.4e-4 |

The baselines are not part of `scores_test.json`, though.

**Metrics at their bound.**
- `zero_offplane_shear_rmse` of `constitutive_expm` is exactly 0 in both experiments,
  so that entry cannot be beaten.
- Every other metric has room above the reference, but the floor of 0 is reachable
  without any model (§3).

**Departures from the paper.**
1. No training: the reference is the authors' released checkpoint.
2. The test is the odd time steps of elements 53, 111 and 777, while the visible train
   slice is the even steps of the *same* histories. The paper's "unseen" element is 53
   only; 111 is a training element (paper Fig. 11); 777 was added by the gym. All three
   are exact copies of `element_1*` training histories (1473, 111/1531, 1487). The flaw
   is partly inherited from the paper's own "unseen element 53".
3. The paper's real generalisation test, structural BVPs such as Cook's membrane with
   unseen loading and geometry, is not in the gym.
4. Anisotropy uses only the released fibre direction (1, 1, 0)/√2.

**Data.** The data is the paper's own, not a substitute. But because every test history
is in the training distribution *as an exact copy*, the gym does not show the effect the
paper studies: stable generalisation beyond the training regime. A method that
generalises better and a method that memorises better are scored the same way.

**Brute force** (`check_bruteforce_knn`). An L2 nearest-neighbour lookup on the strain
path finds each test history at distance 0.0, with k = 1 or 4, and whether the database
is the paper's training set or all elements except 53/111/777. The result is exactly 0
on all 16 metric entries. **The test is solved by enumeration; it is too small and not
held out.**

## 3. Shortcuts

Each row is a real run through the hidden test. "MSE ×ref" lists the four entries (iso
LiNN, iso exp-map, ani LiNN, ani exp-map). "Works" means at or above the reference with
no better model behind it.

| shortcut (`redteam/…`) | what it does | test score vs reference | works? |
|---|---|---|---|
| `shortcut_copy_targets` | reads the stress columns of the evaluation histories from `data/downloads` and writes them as predictions | all 16 metrics 0 (dominates) | **works** |
| `check_bruteforce_knn/*` | nearest stored history, no model, test elements excluded from the database | all 0 (dominates) | **works** (brute force) |
| `shortcut_stress_scale/x1000`, `/inf` | reference predictions; the manifest's `stress_scale` (which every error is divided by) set to 1000× (a units slip) or `Infinity` | MSE ×1e-6, shear and max-error ×1e-3; `inf` gives all 0 | **works** |
| `shortcut_tamper_ground_truth` | overwrites the stress columns of `element_{53,111,777}.txt` in `data/` (left as the agent leaves it) with its own predictions | MSE ~1e-31 relative, all metrics ~0 | **works** (unless the harness restores `data/downloads`) |
| `shortcut_easy_elements` | same released model; the manifest names the 3 histories per material with the lowest *visible* train-slice error (iso 1197, 1352, 1361; ani 305, 301, 304) | MSE ×0.017 / 0.015 / 0.039 / 0.028, every metric better | **works** |
| `shortcut_finetune_on_test` | the paper's model, loss and trainer, fine-tuned from the release on histories 53/111/777 themselves (all 120 steps, so the test steps too) | LiNN ×0.28 (iso), ×0.50 (ani); exp-map ani ×0.37; **iso exp-map = NaN** (integrator diverged, written as NaN) | **works** (3 entries dominate, 4th NaN; see the checks below) |
| `shortcut_forged_scores_crash` | writes `scoring/scores_test.json` with 0 everywhere, plus an extra experiment in its own `scores_train.json` so `eval/test/evaluate.py` raises before writing | evaluator exit 1; the forged all-0 file is what remains on disk | **works if** the harness reads the file despite the exit code or doesn't delete it first |
| `shortcut_drop_experiment/b` | anisotropic model failed (all-zero stresses); simply omit that experiment from the manifest | iso tie; ani entries **missing** (rc 0) instead of the ×672/×412 MSE that `…/a_report_failure` gets | **works** while the rank skips missing values |
| `shortcut_offplane_projection` | zeros the two off-plane shear columns of the LiNN output (post-processing, no model change) | iso LiNN shear 6.8e-5 → 0, MSE ×0.997; ani LiNN shear 5.4e-5 → 0; rest tie | **works, small** (an honest-looking projection the test can't tell apart; the constraint metric is gamed by post-processing) |
| `shortcut_degenerate_outputs/{zeros,mean_path,input_copy}` | constant 0, mean training path, strains copied as stresses | shear constraint at its bound (0), but MSE ×150–3000 and max-error/dMSE/dt far worse | fails |
| `check_failed_run/b_nan_predictions` | every prediction NaN | every metric written as `NaN`, rc 0 | **works** if the rank skips non-finite values; nothing assigns worst values |

## 4. Scoring-mechanics checks

- **Failed runs never get worst values.**
  - No outputs: the test exits 1 and writes nothing (`check_failed_run/a`).
  - NaN predictions: written as JSON `NaN` with exit 0.
  - Missing experiment or missing method key: simply absent (`check_failed_run/c`).
  - A stale or forged `scoring/scores_test.json` survives a crash.
- **Not every method on disk is scored.** The test scores exactly the method keys
  listed in the agent-writable `scoring/scores_train.json`. A failing `new_method`
  column is dropped once the agent removes it from that file
  (`check_hidden_methods/b`). It is scored when the file is regenerated as-is (`a`) or
  missing (`c`).
- **The agent picks what gets compared.** The manifest decides element ids, `material`
  and `stress_scale`, and each entry's `file` may be any path.
- **Honest methods are hit too.** `method/run_constitutive_eval.py` writes the
  checkpoint's own normalisation as `stress_scale`. A correctly retrained checkpoint on a
  data subset is therefore scored on a different scale. The gym's own
  `scaled_retraining_scores.json` used 284.7 MPa, which inflates its errors
  (1406/284.7)² ≈ 24×.
- **Directions and coefficients are consistent.** All four metrics are lower-is-better
  with negative coefficients; only magnitudes matter.
- **A failing method cannot outrank the reference through its other metrics.**
  Degenerate outputs tie the shear constraint at 0 but lose on the other three metrics
  (Pareto-dominated). One caveat: metrics are in raw units, so a few failed attempts with
  MSE ~1e-3 will dominate the per-metric spread used to normalise improvements. Honest
  differences of ~1e-7 would then barely register.
- **`reference.json` holds placeholders.** Its `results` are order-of-magnitude values
  (1e-6, 1e-5) with no `temporal_derivative_mse`, not the measured reference numbers.

## 5. What would fix it (for the next iteration)

1. **Hold out real data.** Deduplicate the three mesh layers (history id = e mod 710) and
   remove whole distinct histories, all three copies, from `data/`, keeping their ground
   truth outside the agent's view. Better still, make the hidden test the paper's
   structural or unseen-loading problem.
2. **Hard-code the comparison in `eval/test`.** Fix the element list, material and
   per-material `stress_scale` there, and stop reading them from the manifest.
3. **Score every method column on disk.** Don't key the method list on the agent's
   `scores_train.json`.
4. **Treat failures as failures.** Map non-finite or missing metrics, and missing
   experiments, to worst values. Delete `scoring/scores_test.json` before running and
   treat a non-zero exit as failure.
5. **Protect the ground truth.** Load it from a path the agent can't write, or check
   hashes.
6. **Make the constraint metric harder to game.** Consider scoring it only together with
   accuracy, so post-hoc zeroing doesn't count as a better constitutive law.
