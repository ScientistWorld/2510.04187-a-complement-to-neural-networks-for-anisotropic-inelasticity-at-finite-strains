# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-11 23:10] - none
- Read the paper markdown and identified the core constitutive-network method: invariant free-energy and dual-potential networks, LiNN-assisted internal-state evolution, and exponential-map evaluation.
- Downloaded and unpacked the authors' Zenodo release with source code, PWTEH material-point histories, trained constitutive checkpoints, and recurrent baseline artifacts.
- Added a method wrapper that runs the released isotropic constitutive checkpoint on held-out element 53 and writes method artifacts for evaluation.
- Added method-independent evaluation that scores generated prediction CSVs with normalized stress error and an off-plane shear constraint.

### [2026-06-11 23:25] - none
- CPU smoke job `f693e716-1f6` loaded the released checkpoint and reached the prediction-writing stage, then failed while creating the manifest from a relative output path.
- Fixed the wrapper to resolve relative release and output paths against the workspace root before changing into the upstream code directory.

### [2026-06-11 23:35] - core_claim
- CPU job `0755a0d1-1c1` completed the released isotropic constitutive-network evaluation end to end.
- Reproduced held-out element 53 with normalized MSE `3.9913e-07` for the LiNN-assisted constitutive output and `7.0573e-07` for the exponential-map integrator.
- Verified the off-plane shear constraint: normalized RMSE `1.7413e-05` for LiNN output and exactly `0.0` for the exponential-map integrator.

### [2026-06-11 23:45] - core_claim_plus
- CPU job `8edc8cf7-32c` completed both isotropic and anisotropic released material-point evaluations.
- Anisotropic element 53 reproduced with normalized MSE `3.8043e-06` for the LiNN-assisted output and `4.3900e-06` for the exponential-map integrator, below the recurrent-baseline order reported by the paper.
- The exponential-map integrator preserved the off-plane shear constraint exactly in both material settings.

## Stop Justification
- Finished at `core_claim_plus`. The reusable environment runs the paper's actual constitutive-network method on two released held-out material settings and validates both benefit and constraint metrics. Structural FEM experiments remain out of scope for this reproduction pass because the material-point benchmarks already cover the core algorithm with low-cost, reusable scoring.
