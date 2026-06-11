import flax.linen as nn
import jax.numpy as jnp
from jax import grad, jacfwd, vmap
from jax.scipy.linalg import expm
from ConstiNNscripts.NNpsi import NNpsi
from ConstiNNscripts.NNphi import NNphi
from NNscripts.Liquid_EM_NN import LiquidSubCell
from NNscripts.helpers import vec_to_lower_triangular
from CONTIscripts.helpers_batch import vec2ten_batch, ten2vec_batch, GLS_from_RCG_batch
from CONTIscripts.psi_invariants_one_fiber import psi_invariants
from CONTIscripts.phi_invariants_one_fiber import phi_invariants
from typing import Sequence, Callable

class iCANN_Liquid_EM(nn.Module):
    """
    Cell for iCANN visco-elasticity.
        
    """
    # Non-default arguments of ICNN for psi
    hidden_dims_convex: Sequence[int]
    activations_convex: Sequence[Callable]
    output_activation: Sequence[Callable]
    hidden_dims_non_convex: Sequence[int]
    activations_non_convex: Sequence[Callable]

    # Non-default arguments of monoICNN for phi
    hidden_f_dims: Sequence[int]
    activations_f: Sequence[Callable]
    hidden_u_dims: Sequence[int]
    activations_u: Sequence[Callable]
    hidden_y_dims: Sequence[int]
    activations_y: Sequence[Callable]
    output_dim_ICNN: Sequence[int]
    hidden_x_dims: Sequence[int]
    activations_x: Sequence[Callable]

    # Non-default for both
    training: bool

    # Non-default for Liquid
    hidden_source_dims: Sequence[int]
    hidden_alpha_dims: Sequence[int]  
    activations_source: Sequence[Callable]
    activations_alpha: Sequence[Callable]

    # Default arguments of both
    pos_J: Sequence[int] = (2,5)
    dropout_rate: float = .3

    # Default for Liquid 
    state_dim: int = 6

    def setup(self):

        self.psi = NNpsi(
            hidden_dims_convex     = self.hidden_dims_convex,
            activations_convex     = self.activations_convex,
            output_activation      = self.output_activation,
            hidden_dims_non_convex = self.hidden_dims_non_convex,
            activations_non_convex = self.activations_non_convex,
            pos_J                  = list(self.pos_J),
            dropout_rate           = self.dropout_rate
        )

        self.phi = NNphi(
            hidden_f_dims   = self.hidden_f_dims,
            activations_f   = self.activations_f,
            hidden_u_dims   = self.hidden_u_dims,
            activations_u   = self.activations_u,
            hidden_y_dims   = self.hidden_y_dims,
            activations_y   = self.activations_y,
            output_dim_ICNN = self.output_dim_ICNN,
            hidden_x_dims   = self.hidden_x_dims,
            activations_x   = self.activations_x,
            dropout_rate    = self.dropout_rate
        )

        self.Liquid = LiquidSubCell(
            hidden_source_dims = self.hidden_source_dims,
            hidden_alpha_dims  = self.hidden_alpha_dims,
            state_dim          = self.state_dim,
            activations_source = self.activations_source,
            activations_alpha  = self.activations_alpha,
        )
        
        return

    def __call__(self, carry, inputs, features):
        # extract dt from inputs
        dt_batch = inputs[:,0]

        # extract RCG from inputs
        RCGvec_batch = inputs[:, 1:7]

        # extract structural vector from inputs
        nvec_batch = inputs[:, 7:10]

        # extract state for LiquidNN
        lower_triangle_batch = vec_to_lower_triangular(carry[:,0:6])

        # stretch at t_0
        Ui_0_batch      = lower_triangle_batch @ jnp.transpose(lower_triangle_batch, axes=(0,2,1))
        Uivec_0_batch   = ten2vec_batch(Ui_0_batch)
        RCGi_0_batch    = Ui_0_batch @ Ui_0_batch
        RCGivec_0_batch = ten2vec_batch(RCGi_0_batch)

        # wrapper functions to call energy and potential
        def call_psi(convex, non_convex):
            return self.psi(convex, non_convex, training=self.training).squeeze()
    
        def call_phi(convex, non_convex):
            return self.phi(convex, non_convex, training=self.training).squeeze()

        # compute gradients / jacobians
        grad_psi_fn              = grad(call_psi, argnums=0)
        grad_psi_batch           = vmap(grad_psi_fn, in_axes=(0,0))
        jac_psi_invariants_fn    = jacfwd(psi_invariants, argnums=(0,1))
        jac_psi_invariants_batch = vmap(jac_psi_invariants_fn, in_axes=(0,0,0))

        grad_phi_fn              = grad(call_phi, argnums=0)
        grad_phi_batch           = vmap(grad_phi_fn, in_axes=(0,0))
        jac_phi_invariants_fn    = jacfwd(phi_invariants, argnums=0)
        jac_phi_invariants_batch = vmap(jac_phi_invariants_fn, in_axes=(0,0,0))

        psi_invariants_batch     = vmap(psi_invariants, in_axes=(0,0,0))
        phi_invariants_batch     = vmap(phi_invariants, in_axes=(0,0,0))

        # evaluate psi invariants at TRIAL state
        psi_invars_trial_batch  = psi_invariants_batch(RCGvec_batch, RCGivec_0_batch, nvec_batch)
        _, jac_RCGi_trial_batch = jac_psi_invariants_batch(RCGvec_batch, RCGivec_0_batch, nvec_batch)

        # evaluate gradient of psi w.r.t. invariants at TRIAL state
        grad_psi_trial = grad_psi_batch(psi_invars_trial_batch, features)

        # get determinant of F (no TRIAL value)
        J = psi_invars_trial_batch[:,5] + 1.

        # driving force at TRIAL state
        dpsidRCGi_trial      = jnp.einsum('bij,bi->bj', jac_RCGi_trial_batch, grad_psi_trial)
        Sigma_trial_batch    = - 2. * Ui_0_batch @ vec2ten_batch(dpsidRCGi_trial) @ Ui_0_batch / J[:, None, None]
        Sigmavec_trial_batch = ten2vec_batch(Sigma_trial_batch)

        # evaluate phi invars at TRIAL state
        phi_invars_trial_batch = phi_invariants_batch(Sigmavec_trial_batch, Uivec_0_batch, nvec_batch)
        jac_Sigma_trial_batch  = jac_phi_invariants_batch(Sigmavec_trial_batch, Uivec_0_batch, nvec_batch)

        # evaluate gradient of phi w.r.t. invariants at TRIAL state
        grad_phi_trial = grad_phi_batch(phi_invars_trial_batch, features)

        # inelastic part of velocity at TRIAL state
        Divec_trial_batch = jnp.einsum('bij,bi->bj', jac_Sigma_trial_batch, grad_phi_trial) / J[:, None]

        # call Liquid neural network with exponential time differecing scheme
        Liquid_inputs            = jnp.concatenate([GLS_from_RCG_batch(RCGvec_batch), Divec_trial_batch],axis=1)
        new_carry                = self.Liquid(carry, Liquid_inputs, dt_batch[:, None])
        new_lower_triangle_batch = vec_to_lower_triangular(new_carry[:,0:6])

        # stretch at t_1
        Ui_batch      = new_lower_triangle_batch @ jnp.transpose(new_lower_triangle_batch, axes=(0,2,1))
        Uivec_batch   = ten2vec_batch(Ui_batch)
        RCGi_batch    = Ui_batch @ Ui_batch
        RCGivec_batch = ten2vec_batch(RCGi_batch)

        # evaluate psi invariants at t_1
        psi_invars_batch              = psi_invariants_batch(RCGvec_batch, RCGivec_batch, nvec_batch)
        jac_RCG_batch, jac_RCGi_batch = jac_psi_invariants_batch(RCGvec_batch, RCGivec_batch, nvec_batch)

        # evaluate gradient of psi w.r.t. invariants at t_1
        grad_psi = grad_psi_batch(psi_invars_batch, features)

        # evaluate second Piola Kirchhoff stress at t_1
        dpsidRCGvec      = jnp.einsum('bij,bi->bj', jac_RCG_batch, grad_psi)
        PK2vec_batch     = 2. * dpsidRCGvec

        # driving force at t_1
        dpsidRCGi      = jnp.einsum('bij,bi->bj', jac_RCGi_batch, grad_psi)
        Sigma_batch    = - 2. * Ui_batch @ vec2ten_batch(dpsidRCGi) @ Ui_batch / J[:, None, None]
        Sigmavec_batch = ten2vec_batch(Sigma_batch)

        # evaluate phi invars at t_1
        phi_invars_batch = phi_invariants_batch(Sigmavec_batch, Uivec_batch, nvec_batch)
        jac_Sigma_batch  = jac_phi_invariants_batch(Sigmavec_batch, Uivec_batch, nvec_batch)

        # evaluate gradient of phi w.r.t. invariants at t_1
        grad_phi = grad_phi_batch(phi_invars_batch, features)

        # inelastic part of velocity at t_1
        Divec_batch = jnp.einsum('bij,bi->bj', jac_Sigma_batch, grad_phi) / J[:, None]
        Di_batch    = vec2ten_batch(Divec_batch)

        # Evolution equation
        res_evo     = RCGi_0_batch - Ui_batch @ expm( - 2. * dt_batch[:, None, None] * Di_batch ) @ Ui_batch
        resvec_evo  = ten2vec_batch(res_evo)

        return new_carry, (PK2vec_batch, resvec_evo)