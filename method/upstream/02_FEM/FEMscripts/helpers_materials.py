import jax.numpy as jnp

def nye2ten(vec,fact):
    return jnp.array([[vec[0], vec[3]/fact, vec[4]/fact],[vec[3]/fact, vec[1], vec[5]/fact],[vec[4]/fact, vec[5]/fact, vec[2]]])

def ten2nye(A,fact):
    return jnp.array([A[0,0], A[1,1], A[2,2], fact*A[0,1], fact*A[0,2], fact*A[1,2]])

def ten2vec(tensor: jnp.ndarray) -> jnp.ndarray:
    """
    Convert a symmetric 3x3 tensor to vector notation (6,).

    Args:
        tensor: jnp.ndarray of shape (3, 3)

    Returns:
        voigt: jnp.ndarray of shape (6,)
               [T11, T22, T33, sqrt(2) T12, sqrt(2) T13, sqrt(2) T23]
    """
    return jnp.array([
        tensor[0, 0],  # T11
        tensor[1, 1],  # T22
        tensor[2, 2],  # T33
        jnp.sqrt(2.) * tensor[0, 1],  # T12
        jnp.sqrt(2.) * tensor[0, 2],  # T13
        jnp.sqrt(2.) * tensor[1, 2],  # T23
    ])

def vec2ten(vec: jnp.ndarray) -> jnp.ndarray:
    """
    Convert a vector in Voigt-like notation (6,) with sqrt(2) factors
    back to a symmetric 3x3 tensor.

    Args:
        vec: jnp.ndarray of shape (6,)
             [T11, T22, T33, sqrt(2) T12, sqrt(2) T13, sqrt(2) T23]

    Returns:
        tensor: jnp.ndarray of shape (3, 3)
    """
    tensor = jnp.array([
        [vec[0],           vec[3] / jnp.sqrt(2.), vec[4] / jnp.sqrt(2.)],
        [vec[3] / jnp.sqrt(2.), vec[1],           vec[5] / jnp.sqrt(2.)],
        [vec[4] / jnp.sqrt(2.), vec[5] / jnp.sqrt(2.), vec[2]]
    ])
    return tensor

def basic_invars(A):
    # invariants
    I1 = jnp.trace(A)
    I2 = .5 * ( jnp.power(I1,2) - jnp.trace(jnp.matmul(A,A)))
    I3 = jnp.linalg.det(A)
    
    # derivatives
    dI1dA = jnp.eye(3)
    dI2dA = I1 * jnp.eye(3) - A
    dI3dA = I3 * jnp.linalg.inv(A)

    return I1, I2, I3, dI1dA, dI2dA, dI3dA

def mixed_invars(C,G):
    # cofactor
    cofC = jnp.linalg.det(C) * jnp.linalg.inv(C)
    return jnp.trace(C@G), jnp.trace(cofC@G), jnp.trace(G)

def stress_invars(A):
    # invariants
    I1 = jnp.trace(A)

    devA = A - I1/3. * jnp.eye(3) 

    I2 = .5 * jnp.trace( devA @ devA )
    I3 = jnp.linalg.det(devA)

    return I1, I2, I3

# isochoric invars
def isochoric_invars(I1,I2,I3):
    return I1/jnp.power(I3,1./3.), I2/jnp.power(I3,2./3.)