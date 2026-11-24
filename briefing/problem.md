# Problem Definition

## Research Question

Learn a finite-strain inelastic (viscoelastic) constitutive law from
stress-strain histories so that it predicts the stress response along loading
histories it has never seen: new loading programs (other rates, holds,
unloading, time increments), non-proportional deformation paths, and fully
three-dimensional deformation although the training data are plane strain.

## Data

The training data are the PWTEH material-point histories of the public Zenodo
release (`data/downloads/NN_Ani_Inelastic/01_NN/DATA/PWTEH/{iso,ani}/plane/`):
quadrature-point histories of a plate with two elliptic holes under one
loading program, for an isotropic and for an anisotropic material (one fibre
family along (1, 1, 0)/sqrt(2)). Each file has 120 rows
`[dt, C11, C22, C33, 2C12, 2C13, 2C23, S11, S22, S33, S12, S13, S23]`
(right Cauchy-Green tensor with engineering shear, second Piola-Kirchhoff
stress in MPa, dt = 0.05 s). The 2130 files are three identical copies of 710
distinct histories (element e, e + 710 and e + 1420 are equal).

## What is evaluated

A submission is a predictor: given strain-driven histories (dt and C at every
step, plus the fibre direction), it returns the stress at every step. It is
scored on loading histories held only by the hidden test, built from new load
programs, and compared with the response of the material the data come from.
See `briefing/evaluation.md` for the interface and metrics.

## Why It Matters

Learned constitutive laws are only useful in mechanics simulations if they stay
accurate and stable outside the exact training trajectories, and if they
respect response properties that hold by physics (for example vanishing
out-of-plane shear stress under plane-strain loading of these materials, and
isotropy of the isotropic material).

## Success Criteria

Low normalized stress error on unseen loading histories in all three settings
(isotropic plane strain, anisotropic plane strain, isotropic 3-D), no diverged
or unstable histories, accurate step-to-step response, and vanishing
out-of-plane shear under plane-strain loading.
