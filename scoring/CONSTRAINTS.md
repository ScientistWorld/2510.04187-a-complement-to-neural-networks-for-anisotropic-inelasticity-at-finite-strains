# Scientist Constraints

## Data

Use the PWTEH material-point histories supplied by the Zenodo release for this
benchmark. Do not add external finite-element simulations, extra labeled
stress-strain histories, or alternative test elements when reporting the
`isotropic_material_point` score.

## Evaluation Split

Element 53 is the fixed held-out isotropic plane-strain evaluation history for
the first benchmark. Do not tune hyperparameters on this element and do not
replace it with easier histories.

## Output Contract

Predictions must be written in the CSV format consumed by `eval/evaluate_outputs.py`.
Evaluation must continue to read method artifacts from `outputs/`, not call the
scientist's method implementation directly.

## Compliance Checklist

- [ ] Uses the released PWTEH isotropic element data for this benchmark.
- [ ] Reports scores on element 53 without substituting another test path.
- [ ] Writes prediction artifacts under `outputs/` and scores them with `scripts/evaluate.sh`.
- [ ] Does not modify `eval/` to import from `method/`.
