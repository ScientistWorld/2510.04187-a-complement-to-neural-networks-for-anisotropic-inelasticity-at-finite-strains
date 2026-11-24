# Research Direction

## Research Problem

Learn finite-strain inelastic constitutive laws from stress-strain histories
that predict the stress response accurately and stably along unseen loading
histories: other load programs and rates, non-proportional paths, and
three-dimensional deformation not present in the plane-strain training data.

## Core Contribution

The work should remain in learned constitutive modelling: a material model
with internal state, learned from the released histories, that maps a strain
history to a stress history and could be used inside a finite-element code.

## Approach Scope

Network parameterizations, invariants and symmetries, energy / dissipation
structure, internal-state representation, time integration, losses, training
schedules and data handling of the released histories are all in scope.

## Where the reference falls short

The reference predictors trade off: one stays finite everywhere but is much
less accurate under three-dimensional loading; the other is accurate in 3-D
but its stresses diverge on a few unseen in-plane histories. Both are about an
order of magnitude above the error floor of the task.

## Out of Bounds

- Reimplementing or calibrating the material law the data were generated with.
- Training on the validation histories or on any history not in the release.
- Lookup or interpolation of stored stress histories instead of a constitutive
  response with internal state.
- Anything that reads, writes or depends on `eval/` or `scoring/`.
