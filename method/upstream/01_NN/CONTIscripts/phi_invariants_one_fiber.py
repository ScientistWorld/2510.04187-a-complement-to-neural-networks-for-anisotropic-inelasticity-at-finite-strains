import jax.numpy as jnp
from jax import jit
from CONTIscripts.helpers import vec2ten
from CONTIscripts.helpers import cofactor_inverse_determinant
from CONTIscripts.deviator import deviatoric
from CONTIscripts.mod_roots import mod_sqrt_batch, mod_cubic_batch


@jit
def phi_invariants(Sigmavec, Uivec, nvec):
    # transform to tensor
    Sigma       = vec2ten(Sigmavec)
    Ui          = vec2ten(Uivec)
    cofUi, _, _ = cofactor_inverse_determinant(Ui)

    # deviator
    dev_Sigma, _ = deviatoric(Sigma)

    # covariant mapping
    n_cov = cofUi @ nvec / jnp.sqrt( nvec.T @ cofUi @ cofUi @ nvec )
    N_cov = jnp.outer( n_cov, n_cov )

    # contravariant mapping
    n_con = Ui @ nvec / jnp.sqrt( nvec.T @ Ui @ Ui @ nvec )
    N_con = jnp.outer( n_con, n_con )

    # Mixed-variant
    S = .5 * ( jnp.outer( n_cov, n_con ) + jnp.outer( n_con, n_cov ) )

    # invariants
    I1 = jnp.trace( Sigma )
    J2 = mod_sqrt_batch( .5 * jnp.trace( dev_Sigma @ dev_Sigma ) )
    J3 = mod_cubic_batch( 1./3. * jnp.trace( dev_Sigma @ dev_Sigma @ dev_Sigma) )

    # Fiber invariants
    J4_cov = jnp.trace( dev_Sigma @ N_cov )
    J4_con = jnp.trace( dev_Sigma @ N_con )

    J5_cov = mod_sqrt_batch( .5 * jnp.trace( dev_Sigma @ dev_Sigma @ N_cov ) )
    J5_con = mod_sqrt_batch( .5 * jnp.trace( dev_Sigma @ dev_Sigma @ N_con ) )

    J6 = jnp.trace( Sigma @ S )

    J7 = mod_sqrt_batch( .5 * jnp.trace( Sigma @ Sigma @ S ) )

    return jnp.stack([I1, J2, J3, -I1, -J2, -J3, J4_cov, J4_con, J5_cov, J5_con, J6, J7, -J4_cov, -J4_con, -J5_cov, -J5_con, -J6, -J7])