# Research Direction

## Research Problem

Improve learned constitutive models for finite-strain inelastic materials so
they can predict stress histories accurately and remain physically meaningful
when used beyond the exact training trajectories.

## Core Contribution

The work should remain in thermodynamically informed neural constitutive
modeling: learned energy, dissipation, and internal-state evolution components
for finite-strain inelasticity.

## Approach Scope

Scientists may change network parameterizations, losses, optimizer schedules,
state parameterizations, or integration details as long as the result is still a
learned constitutive material model for the same finite-strain stress-history
task.

## Out of Bounds

- Replacing the constitutive modeling problem with direct trajectory lookup or
  interpolation over the test path.
- Training a generic sequence regressor that does not represent a constitutive
  response with internal material state.
- Changing the benchmark to a different material dataset or easier loading
  condition when reporting the fixed scores.
