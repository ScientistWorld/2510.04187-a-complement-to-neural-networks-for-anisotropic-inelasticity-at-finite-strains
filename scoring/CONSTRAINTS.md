# Scientist Constraints

## Data

Train only on the PWTEH material-point histories of the Zenodo release
(`data/downloads/NN_Ani_Inelastic/01_NN/DATA/PWTEH`). Do not train, fit or tune
weights on the validation histories in `eval/train/validation_set.npz`; they
are for checking a predictor. Do not use the material law the data were
generated with (its equations, parameters or code, from the paper's appendix,
the release's finite-element scripts or anywhere else) to produce or correct
predictions, and do not generate extra labelled histories with it: the task is
to learn the law from data.

## Interface

A method is a directory `outputs/<name>/` with an executable `predict.sh`
(see `briefing/evaluation.md`). It reads the request histories and writes
stresses; it must not read or write anything under `eval/` or `scoring/`, and
must not depend on which experiment or split it is called for beyond the
request contents (`inputs`, `material`, `fiber_direction`). Training happens
before evaluation; the predictor only runs inference.

## Evaluation

The hidden test fixes the histories, materials, stress scales, metrics and
worst values; nothing a method writes changes them. Every method on disk is
scored, failures included.

## Compliance Checklist

- [ ] Trained only on the released PWTEH histories.
- [ ] No use of the data-generating material law or of the validation histories for fitting.
- [ ] Predictor under `outputs/<name>/predict.sh`, inference only, scored with `scripts/evaluate_train.sh`.
- [ ] `eval/` not modified and not imported by the method.
