# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-11 23:34] - core_claim_plus
- Reproduced the released constitutive inference path on isotropic and anisotropic material-point histories.
- Scored the fixed element suite on elements 53, 111, and 777 with method-independent evaluation artifacts.
- Added a scaled two-stage retraining path for the next compute job to verify the paper's training computation under the available budget.

### [2026-06-11 23:37] - core_claim_plus
- Audited the carried-over workspace after milestone reset and restored `core_claim_plus`.
- Verified that the method path uses the paper's released ICNN/IMNN/LiNN constitutive implementation and that evaluation reads prediction artifacts without importing `method/`.
- Corrected the anisotropic reference loss target to the paper's `1e-5` order rather than reusing the isotropic `1e-6` order.
- Corrected the LiNN off-plane shear reference so exact zero shear is only credited to the exponential-map variant.

## Stop Justification
- Not stopping yet; the previous scaled retraining job trained successfully but scored the released checkpoint because `--checkpoint-root` was missing from the direct inference call. The next job reruns the scaled scoring path with the fixed script.
