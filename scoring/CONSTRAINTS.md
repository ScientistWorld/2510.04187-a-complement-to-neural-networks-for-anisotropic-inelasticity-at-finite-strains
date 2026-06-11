# Scientist Constraints

## Data

Use the PWTEH material-point histories supplied by the Zenodo release for this
benchmark. Do not add external finite-element simulations or extra labeled
stress-strain histories when reporting the material-point scores.

## Evaluation Split

Elements 53, 111, and 777 are the fixed material-point evaluation histories for
the isotropic and anisotropic benchmarks. Element 53 is the paper's held-out
example from the released evaluation scripts; elements 111 and 777 extend the
same released benchmark family. Do not tune hyperparameters on these elements
and do not replace them with easier histories.

## Output Contract

Predictions must be written in the CSV format consumed by `eval/evaluate_outputs.py`.
Evaluation must continue to read method artifacts from `outputs/`, not call the
scientist's method implementation directly.

## Compliance Checklist

- [ ] Uses the released PWTEH element data for these benchmarks.
- [ ] Reports scores on elements 53, 111, and 777 without substituting easier paths.
- [ ] Writes prediction artifacts under `outputs/` and scores them with `scripts/evaluate.sh`.
- [ ] Does not modify `eval/` to import from `method/`.
