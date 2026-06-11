# Reproduction Milestones

**Current: core_claim**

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

## Stop Justification
- Not stopped. The core claim is reproduced on the isotropic material-point setting; an anisotropic material-point expansion is being submitted next.
