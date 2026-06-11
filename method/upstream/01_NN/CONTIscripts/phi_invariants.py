import jax.numpy as jnp
from jax import jit
from CONTIscripts.helpers import vec2ten
from CONTIscripts.deviator import deviatoric
from CONTIscripts.mod_roots import mod_sqrt_batch, mod_cubic_batch

@jit
def phi_invariants(Sigmavec):
    # transform to tensor
    Sigma = vec2ten(Sigmavec)

    # deviator
    dev_Sigma, _ = deviatoric(Sigma)

    # invariants
    I1 = jnp.trace( Sigma )
    J2 = mod_sqrt_batch( .5 * jnp.trace( dev_Sigma @ dev_Sigma ) )
    J3 = mod_cubic_batch( 1./3. * jnp.trace( dev_Sigma @ dev_Sigma @ dev_Sigma) )

    return jnp.stack([I1, J2, J3, -I1, -J2, -J3])