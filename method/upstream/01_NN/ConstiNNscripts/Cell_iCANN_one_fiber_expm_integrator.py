import flax.linen as nn
import jax.numpy as jnp
from jax import grad, jacfwd, vmap
from jax.scipy.linalg import expm
from ConstiNNscripts.NNpsi import NNpsi
from ConstiNNscripts.NNphi import NNphi
from CONTIscripts.helpers_batch import vec2ten_batch, ten2vec_batch
from CONTIscripts.psi_invariants_one_fiber import psi_invariants
from CONTIscripts.phi_invariants_one_fiber import phi_invariants
from CONTIscripts.Generating_func_square_root import generating_function_square_root
from typing import Sequence, Callable

class iCANN_expm_integrator(nn.Module):
    """
    Cell for iCANN visco-elasticity.
        Integrated by an explicit exponential integrator map scheme.
        Ui = sqrtm( Ci ) is computed using a generating function.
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

    # Default arguments of both
    pos_J: Sequence[int] = (2,5)
    dropout_rate: float = .3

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
        
        return

    def __call__(self, carry, inputs, features):
        # extract dt from inputs
        dt_batch = inputs[:,0]

        # extract RCG from inputs
        RCGvec_batch = inputs[:, 1:7]

        # extract structural vector from inputs
        nvec_batch = inputs[:, 7:10]

        # extract state
        Uivec_0_batch   = carry[:,0:6]
        Ui_0_batch      = vec2ten_batch(Uivec_0_batch)
        RCGi_0_batch    = Ui_0_batch @ Ui_0_batch
        RCGivec_0_batch = ten2vec_batch(RCGi_0_batch)

        RCGvec_0_batch  = carry[:,6:13]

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

        sqrtm_fn                 = grad(generating_function_square_root, argnums=0)
        sqrtm_batch              = vmap(sqrtm_fn, in_axes=0)

        # evaluate psi invariants at t_0
        psi_invars_0_batch  = psi_invariants_batch(RCGvec_0_batch, RCGivec_0_batch, nvec_batch)
        _, jac_RCGi_0_batch = jac_psi_invariants_batch(RCGvec_0_batch, RCGivec_0_batch, nvec_batch)

        # evaluate gradient of psi w.r.t. invariants at t_0
        grad_psi_0 = grad_psi_batch(psi_invars_0_batch, features)

        # get determinant of F at t_0
        J_0 = psi_invars_0_batch[:,5] + 1.

        # driving force at t_0
        dpsidRCGi_0      = jnp.einsum('bij,bi->bj', jac_RCGi_0_batch, grad_psi_0)
        Sigma_0_batch    = - 2. * Ui_0_batch @ vec2ten_batch(dpsidRCGi_0) @ Ui_0_batch / J_0[:, None, None]
        Sigmavec_0_batch = ten2vec_batch(Sigma_0_batch)

        # evaluate phi invars at t_0
        phi_invars_0_batch = phi_invariants_batch(Sigmavec_0_batch, Uivec_0_batch, nvec_batch)
        jac_Sigma_0_batch  = jac_phi_invariants_batch(Sigmavec_0_batch, Uivec_0_batch, nvec_batch)

        # evaluate gradient of phi w.r.t. invariants at t_0
        grad_phi_0 = grad_phi_batch(phi_invars_0_batch, features)

        # inelastic part of velocity at t_0
        Divec_0_batch = jnp.einsum('bij,bi->bj', jac_Sigma_0_batch, grad_phi_0) / J_0[:, None]
        Di_0_batch    = vec2ten_batch(Divec_0_batch)    

        # update RCGi by explicit exponential integrator
        dt_batch      = dt_batch[:, None, None]
        RCGi_batch    = Ui_0_batch @ expm( 2. * dt_batch * Di_0_batch ) @ Ui_0_batch
        RCGivec_batch = ten2vec_batch(RCGi_batch)

        # compute square root for Ui at t_1
        Uivec_batch = sqrtm_batch(RCGivec_batch)

        # evaluate second Piola Kirchhoff stress at t_1
        psi_invars_batch = psi_invariants_batch(RCGvec_batch, RCGivec_batch, nvec_batch)
        jac_RCG_batch, _ = jac_psi_invariants_batch(RCGvec_batch, RCGivec_batch, nvec_batch)
        grad_psi         = grad_psi_batch(psi_invars_batch, features)
       
        dpsidRCGvec      = jnp.einsum('bij,bi->bj', jac_RCG_batch, grad_psi)
        PK2vec_batch     = 2. * dpsidRCGvec

        # Combine the new carry
        new_carry = jnp.concatenate([Uivec_batch, RCGvec_batch], axis=-1)

        return new_carry, PK2vec_batch