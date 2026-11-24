# Experiment Overview

All three experiments ask the same question: does a constitutive law learned
from the released plate histories predict the stress response along loading
histories it has never seen? Each is scored on 128 hidden histories (and 128
visible validation histories of the same kind) with 150 steps, driven by new
load programs (ramps, holds, unloading, other rates and time increments) and
non-proportional mixes of two deformation modes.

## isotropic_material_point

Isotropic material, plane-strain histories. Establishes accuracy and stability
on unseen in-plane loading programs, and whether the prediction keeps the
out-of-plane shear stresses at zero, which material symmetry demands under
plane-strain loading.

## anisotropic_material_point

Anisotropic material with one fibre family in the plane, plane-strain
histories. Same questions when the response depends on direction; the
training data cover a single loading program, so the direction-dependent rate
response has to generalize.

## isotropic_3d_loading

Isotropic material, fully three-dimensional histories, although the training
data are plane strain only. Establishes whether the learned law transfers to
deformation states outside the training regime, as needed in a 3-D structural
simulation.
