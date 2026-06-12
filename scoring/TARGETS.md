# Evaluation Targets

## Primary: isotropic_material_point

Tests whether a learned constitutive response predicts isotropic plane-strain
material-point stress histories accurately, including the paper's held-out
element 53.

- **Metric**: `normalized_mse` (lower is better)
- **Run**: `bash scripts/evaluate.sh outputs/method`

## Constraint: isotropic_material_point

Tests whether the same prediction avoids spurious off-plane shear stresses in a
loading condition where those components should remain negligible.

- **Metric**: `zero_offplane_shear_rmse` (lower is better)
- **Run**: `bash scripts/evaluate.sh outputs/method`

## Shape: isotropic_material_point

Tests whether the predicted stress trajectory follows the step-to-step shape of
the reference history rather than only matching absolute stress levels.

- **Metric**: `temporal_derivative_mse` (lower is better)
- **Run**: `bash scripts/evaluate.sh outputs/method`

## Primary: anisotropic_material_point

Tests whether a learned constitutive response predicts anisotropic plane-strain
material-point stress histories accurately, including the paper's held-out
element 53.

- **Metric**: `normalized_mse` (lower is better)
- **Run**: `bash scripts/evaluate.sh outputs/method`

## Constraint: anisotropic_material_point

Tests whether the anisotropic prediction avoids spurious off-plane shear
stresses in the released plane-strain example.

- **Metric**: `zero_offplane_shear_rmse` (lower is better)
- **Run**: `bash scripts/evaluate.sh outputs/method`

## Shape: anisotropic_material_point

Tests whether the predicted anisotropic stress trajectory follows the
step-to-step shape of the reference history.

- **Metric**: `temporal_derivative_mse` (lower is better)
- **Run**: `bash scripts/evaluate.sh outputs/method`
