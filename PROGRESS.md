# Progress

## What Works

- The paper's released code has been vendored into `method/upstream`.
- `scripts/download.sh` can fetch the verified Zenodo archives and unpack the full release into `data/downloads/`.
- `method/run_constitutive_eval.py` wraps the paper's released isotropic constitutive checkpoint and writes prediction CSVs without plotting.
- `eval/evaluate_outputs.py` reads only method artifacts and writes `scoring/scores.json`.

## Results

No reproduced numbers have been claimed yet. The first job will run the method
and compare generated scores against the reference schema.

## Remaining

- Run the packaged isotropic material-point evaluation in the compute container.
- Inspect `scoring/scores.json`; if the method errors are plausible and below the recurrent-baseline order of magnitude, update milestone to `core_claim`.
- Expand to anisotropic material-point histories and/or structural FEM results if budget permits.

## Issues

- CPU smoke job `f693e716-1f6` failed after model inference because `method/run_constitutive_eval.py` tried to call `relative_to(WORKSPACE)` on a relative output path after changing into the upstream code directory. The fix normalizes `--release` and `--output` to absolute workspace paths before inference.

## Deviations from Paper

- This first reproduction uses the authors' released trained checkpoint rather than retraining the full 10,000-epoch model. The algorithm and data are unchanged; this is a compute-saving use of released artifacts for the first verification run.
- The first benchmark is reduced to the isotropic material-point evaluation on element 53. The paper also reports anisotropic material-point and full finite-element structural evaluations, which remain future expansion targets.
