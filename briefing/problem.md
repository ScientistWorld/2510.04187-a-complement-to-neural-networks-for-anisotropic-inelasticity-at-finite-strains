# Problem Definition

## Research Question

Learn a finite-strain inelastic constitutive law from stress-strain histories so
that it can predict stresses along unseen loading paths and remain usable inside
finite-element simulations. The benchmark focuses on plane-strain perforated
plate-with-two-elliptic-holes material-point histories generated from a
classical reference model.

## Why It Matters

Accurate learned constitutive laws can reduce the manual work needed to build
material models, but they are only useful in mechanics simulations if they stay
stable and respect physically meaningful response constraints outside the exact
training trajectory.

## Success Criteria

A successful solution predicts all six stress components with low normalized
error on held-out material-point histories and preserves response constraints
that should hold for the evaluated loading condition, such as negligible
off-plane shear stress under the isotropic plane-strain setting.
