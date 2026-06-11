import jax.numpy as jnp
from jax import jit
from CONTIscripts.helpers import vec2ten
from CONTIscripts.helpers import cofactor_inverse_determinant
from CONTIscripts.helpers import outer_tensor_product

@jit
def psi_invariants(RCGvec, RCGivec, nvec):
    # tranform to tensor notation
    RCG  = vec2ten(RCGvec)
    RCGi = vec2ten(RCGivec)

    # cofactor, inverse, det
    cofRCG, _, detRCG           = cofactor_inverse_determinant(RCG)
    cofRCGi, invRCGi, detRCGi   = cofactor_inverse_determinant(RCGi)

    # structural tensor
    N = jnp.outer(nvec, nvec)
    M = N / jnp.trace( RCGi @ N )

    # invariant function
    def inv_func_1(x):
        return jnp.trace( x ) - 3. - jnp.log( jnp.linalg.det( x ) )
    
    def inv_func_2(x):
        return x - 1. - jnp.log( x )
    
    def inv_func_3(x):
        return jnp.log( jnp.cosh( jnp.maximum(x, 0.) ) )

    # --- elastic invariants
    # RCGe
    I1e = inv_func_1( RCG @ invRCGi )
    
    # cofRCGe
    I2e = inv_func_1( cofRCG @ RCGi / detRCGi )
    
    # det( Fe )
    I3e = inv_func_2( jnp.sqrt( detRCG / detRCGi ) )

    # --- total invariants
    # RCGe Bi
    I1 = inv_func_1( RCG )

    # cofRCGe cofBi
    I2 = inv_func_1( cofRCG )

    # det( F )
    I3  = inv_func_2( jnp.sqrt( detRCG ) )

    # --- remaining mixed
    # cofRCGe Bi
    I5ei = inv_func_1( RCGi @ cofRCG @ RCGi / detRCGi )
    
    # RCGe cofBi
    I6ei = inv_func_1( invRCGi @ RCG @ invRCGi * detRCGi )

    # --- inelastic invariants
    # Bi
    I1i = inv_func_1( RCGi )
    
    # cofBi
    I2i = inv_func_1( cofRCGi )

    # --- Fiber invariants
    # -- elastic
    # RCGe N_norm
    K1e = inv_func_3( jnp.trace( RCG @ M ) - 1. )

    # cofRCGe N_norm
    K2e = inv_func_3( jnp.trace( RCGi @ cofRCG @ RCGi @ M / detRCGi ) - 1. )

    # -- mixed
    # RCGe Bi N_norm
    K3ei = inv_func_3( jnp.trace( RCG @ invRCGi @ outer_tensor_product( RCGi , M @ RCGi ) ) - 2. )

    # -- inelastic
    # Bi N_norm
    K1p = inv_func_3( jnp.trace( RCGi @ M @ RCGi ) - 1. )

    # cofBi N_norm
    K2p = inv_func_3( jnp.trace( detRCGi * M ) - 1. )

    return jnp.array([I1e, I2e, I3e, I1, I2, I3, I5ei, I6ei, I1i, I2i, K1e, K2e, K3ei, K1p, K2p])