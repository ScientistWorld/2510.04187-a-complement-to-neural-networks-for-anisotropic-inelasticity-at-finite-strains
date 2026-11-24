# Paper's Method

## Key Contribution

The paper combines thermodynamically structured neural constitutive modeling
with a liquid-neural-network auxiliary evolution model for anisotropic
finite-strain inelasticity. The auxiliary model is used to stabilize training of
the hidden inelastic state, while the evaluated constitutive model can use the
learned free energy and dissipation potential in an explicit exponential-map
integrator.

## Approach

The free energy is represented with invariant inputs and a modified input
convex neural network. The dual dissipation potential is represented by a
composition of an ICNN and the paper's input monotone neural network so that it
can be nonconvex in the required variables while preserving the dissipative
structure. A LiNN predicts the internal inelastic stretch update during
training; the positive definite internal tensor is parameterized through a
Cholesky-style representation. The loss combines stress prediction error with a
large penalty on the implicit evolution residual.

The released implementation trains separate isotropic and anisotropic
plane-strain models on PWTEH material-point histories and provides both the
LiNN-assisted direct prediction and an exponential-map constitutive integrator
using the learned potentials.

## Main Claims

The primary claim is that the structured constitutive neural model can match
reference stress histories accurately while preserving the physically relevant
response structure needed by finite-element simulations. Secondary claims are
that the LiNN auxiliary dynamics make training stable and that the learned
material model generalizes into structural simulations such as Cook's membrane.

## In this gym

`method/predict_constitutive.py` runs the authors' released checkpoints through
their own JAX/Flax code (`method/upstream`) behind the gym's predictor
interface: `outputs/constitutive_liquid` (LiNN-assisted update of the inelastic
stretch, N_Consti^LiNN) and `outputs/constitutive_expm` (explicit
exponential-map update with the same learned potentials, N_Consti^Exp).
`redteam/common/train.py` continues or repeats the paper's two-stage training
(pre-training on one history, then full-batch Adam with clipping and the
lambda_evo = 1000 evolution penalty) at reduced scale.

Observed on unseen loading histories: the LiNN-assisted inference never
diverges but its auxiliary network is not isotropic, so its error grows by two
orders of magnitude under 3-D loading; the exponential-map inference is
isotropic by construction and accurate in 3-D, but the learned dissipation
potential produces non-finite stresses on about 2% of in-plane histories (also
on 2.5% / 10% of the released iso / ani training histories), which sub-stepping
does not remove.
