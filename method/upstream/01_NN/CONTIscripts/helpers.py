from jax import jit
import jax.numpy as jnp

@jit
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

@jit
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

import jax.numpy as jnp

@jit
def cofactor_inverse_determinant(tensor: jnp.ndarray):
    """
    Compute the cofactor matrix, inverse, and determinant of a symmetric 3x3 matrix
    using explicit determinant formula.

    Args:
        tensor: jnp.ndarray of shape (3, 3), symmetric matrix

    Returns:
        cofactor: jnp.ndarray of shape (3, 3)
        inverse: jnp.ndarray of shape (3, 3)
        det: scalar, determinant of the tensor
    """
    # Extract components (using symmetry)
    a = tensor[0, 0]
    b = tensor[0, 1]
    c = tensor[0, 2]
    d = tensor[1, 1]
    e = tensor[1, 2]
    f = tensor[2, 2]

    # Determinant using explicit formula
    det = (
        a * (d * f - e * e)
        - b * (b * f - c * e)
        + c * (b * e - c * d)
    )

    # Cofactor matrix (still using general formula)
    cofactor = jnp.empty((3, 3))
    cofactor = cofactor.at[0, 0].set(d * f - e * e)
    cofactor = cofactor.at[0, 1].set(-(b * f - c * e))
    cofactor = cofactor.at[0, 2].set(b * e - c * d)

    cofactor = cofactor.at[1, 0].set(-(b * f - c * e))
    cofactor = cofactor.at[1, 1].set(a * f - c * c)
    cofactor = cofactor.at[1, 2].set(-(a * e - b * c))

    cofactor = cofactor.at[2, 0].set(b * e - c * d)
    cofactor = cofactor.at[2, 1].set(-(a * e - b * c))
    cofactor = cofactor.at[2, 2].set(a * d - b * b)

    # Inverse = adjugate / det
    inverse = cofactor / det

    return cofactor, inverse, det

@jit
def undo_6x6_scaling(C_mandel):
    """
    Reverses the Mandel scaling of a 6×6 elasticity matrix.
    Assumes:
      - C_mandel is a symmetric 6×6 matrix in Mandel notation
      - upper right and lower left 3×3 blocks were scaled by sqrt(2)
      - lower right 3×3 block was scaled by 2
    """
    return (
        C_mandel
        .at[0:3, 3:6].divide(jnp.sqrt(2))
        .at[3:6, 0:3].divide(jnp.sqrt(2))
        .at[3:6, 3:6].divide(2.0)
    )

@jit
def outer_tensor_product(A,B):
    return (jnp.trace(A) * jnp.trace(B) - jnp.trace(A@B)) * jnp.eye(3) + jnp.transpose(A@B + B@A - jnp.trace(A)*B - jnp.trace(B)*A )