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
