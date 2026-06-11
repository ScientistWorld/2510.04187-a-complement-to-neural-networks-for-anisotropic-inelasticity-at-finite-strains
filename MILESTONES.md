# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-11 00:00] - core_claim
- Existing released-checkpoint material-point runs reproduce the paper's core
  stress-prediction claim on isotropic and anisotropic element 53.
- Prepared an expanded element sweep for a CPU test job; milestone remains
  `core_claim` until those fresh scores return.

### [2026-06-11 23:27] - core_claim_plus
- CPU job `8b8ab3a9-016` successfully reran the released constitutive ICNN/IMNN/LiNN networks on isotropic and anisotropic PWTEH elements 53, 111, and 777.
- The expanded material-point suite preserves the core stress-accuracy claim and off-plane shear constraint across both material regimes.

## Stop Justification
- Stopping at `core_claim_plus`: material-point core claim is reproduced on multiple elements and both isotropic/anisotropic settings. Structural FEM packaging remains a larger future extension.
