import jax.numpy as jnp
from jax import jit
from CONTIscripts.helpers import vec2ten
from CONTIscripts.helpers import cofactor_inverse_determinant
from CONTIscripts.helpers import outer_tensor_product

@jit
def psi_invariants(RCGvec, RCGivec):
    # tranform to tensor notation
    RCG  = vec2ten(RCGvec)
    RCGi = vec2ten(RCGivec)

    # cofactor, inverse, det
    cofRCG, _, detRCG           = cofactor_inverse_determinant(RCG)
    cofRCGi, invRCGi, detRCGi   = cofactor_inverse_determinant(RCGi)

    # invariant function
    def inv_func_1(x):
        return jnp.trace( x ) - 3. - jnp.log( jnp.linalg.det( x ) )
    
    def inv_func_2(x):
        return x - 1. - jnp.log( x )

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

    return jnp.array([I1e, I2e, I3e, I1, I2, I3, I5ei, I6ei, I1i, I2i])