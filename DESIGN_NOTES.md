# Train/Test Evaluation Design Notes

> **Superseded (iteration 11, hardening).** This describes the earlier element-53/111/777 even/odd-step design. The current test design, results and remaining limitations are in `HARDENING.md` and `briefing/evaluation.md`.

## Checked

- Reviewed `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` for copy-paste mistakes. Train invokes `eval/train/evaluate.py` and writes `scoring/scores_train.json`; test invokes `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Checked for hardcoded method defaults in the split scripts. Methods are still discovered from prediction columns in the submitted output artifacts.
- Checked for train/test cross-imports. The slice evaluators duplicate their small helpers and do not import from each other.
- Checked for paper-agreement metric names in the active eval/reference files. No nonzero metric is framed as matching published numbers.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on both split scripts and parsed `scoring/reference.json`.

## Changed

- Fixed a target-tampering shortcut: both split evaluators now load ground-truth stresses from the released PWTEH element files named by each manifest entry's `material` and `element`, instead of trusting `target_*` columns inside method-produced CSVs.
- Added shape checks so a method artifact must provide one prediction row for each scored ground-truth row in the slice.
- Added `temporal_derivative_mse` to both train and test scoring. This adds a trajectory-shape angle in addition to pointwise normalized MSE, max error, and the off-plane shear constraint.
- Added the required `description` fields to all active metric definitions in `scoring/reference.json`.

## Runtime Concerns For The Runner

- I did not run the evaluators or compute scores in this iteration by instruction. The next runner should verify that the released data path exists after `scripts/download.sh` and that current output artifacts still align row-for-row with those released histories.
- The train/test split is still an even/odd timestep split over the same elements. The new derivative metric and neutral ground truth make it harder to game, but it is not a held-out element/domain split. If future iterations can afford changing method output generation, a stronger test would reserve whole elements or loading histories.
- `temporal_derivative_mse` is newly declared and should appear in both generated score files on the next evaluation run.
