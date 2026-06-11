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
