from jax import jit
import jax.numpy as jnp

@jit
def ten2vec_batch(tensor: jnp.ndarray) -> jnp.ndarray:
    """
    Convert a batch of symmetric 3x3 tensors to vector notation (6,) with sqrt(2) factors.

    Args:
        tensor: jnp.ndarray of shape (batch_size, 3, 3)

    Returns:
        voigt: jnp.ndarray of shape (batch_size, 6)
               [T11, T22, T33, sqrt(2) T12, sqrt(2) T13, sqrt(2) T23]
    """
    sqrt2 = jnp.sqrt(2.)

    return jnp.stack([
        tensor[:, 0, 0],                # T11
        tensor[:, 1, 1],                # T22
        tensor[:, 2, 2],                # T33
        sqrt2 * tensor[:, 0, 1],        # T12
        sqrt2 * tensor[:, 0, 2],        # T13
        sqrt2 * tensor[:, 1, 2],        # T23
    ], axis=1)  # shape (batch_size, 6)

@jit
def vec2ten_batch(vec: jnp.ndarray) -> jnp.ndarray:
    """
    Convert a batch of vectors in Voigt-like notation (6,) back to symmetric 3x3 tensors.

    Args:
        vec: jnp.ndarray of shape (batch_size, 6)
             [T11, T22, T33, sqrt(2) T12, sqrt(2) T13, sqrt(2) T23]

    Returns:
        tensor: jnp.ndarray of shape (batch_size, 3, 3)
    """
    sqrt2 = jnp.sqrt(2.)

    batch_size = vec.shape[0]
    tensor = jnp.zeros((batch_size, 3, 3))

    tensor = tensor.at[:, 0, 0].set(vec[:, 0])               # T11
    tensor = tensor.at[:, 1, 1].set(vec[:, 1])               # T22
    tensor = tensor.at[:, 2, 2].set(vec[:, 2])               # T33

    tensor = tensor.at[:, 0, 1].set(vec[:, 3] / sqrt2)       # T12
    tensor = tensor.at[:, 1, 0].set(vec[:, 3] / sqrt2)

    tensor = tensor.at[:, 0, 2].set(vec[:, 4] / sqrt2)       # T13
    tensor = tensor.at[:, 2, 0].set(vec[:, 4] / sqrt2)

    tensor = tensor.at[:, 1, 2].set(vec[:, 5] / sqrt2)       # T23
    tensor = tensor.at[:, 2, 1].set(vec[:, 5] / sqrt2)

    return tensor

@jit
def cofactor_inverse_determinant_batch(tensor: jnp.ndarray):
    """
    Compute the cofactor matrix, inverse, and determinant of a batch of symmetric 3x3 matrices.

    Args:
        tensor: jnp.ndarray of shape (batch_size, 3, 3)

    Returns:
        cofactor: jnp.ndarray of shape (batch_size, 3, 3)
        inverse: jnp.ndarray of shape (batch_size, 3, 3)
        det: jnp.ndarray of shape (batch_size,)
    """
    # Extract components (using symmetry)
    a = tensor[:, 0, 0]  # shape (batch_size,)
    b = tensor[:, 0, 1]
    c = tensor[:, 0, 2]
    d = tensor[:, 1, 1]
    e = tensor[:, 1, 2]
    f = tensor[:, 2, 2]

    # Determinant using explicit formula
    det = (
        a * (d * f - e * e)
        - b * (b * f - c * e)
        + c * (b * e - c * d)
    )  # shape (batch_size,)

    # Cofactor matrix (batch_size, 3, 3)
    cofactor = jnp.zeros((tensor.shape[0], 3, 3))

    cofactor = cofactor.at[:, 0, 0].set(d * f - e * e)
    cofactor = cofactor.at[:, 0, 1].set(-(b * f - c * e))
    cofactor = cofactor.at[:, 0, 2].set(b * e - c * d)

    cofactor = cofactor.at[:, 1, 0].set(-(b * f - c * e))
    cofactor = cofactor.at[:, 1, 1].set(a * f - c * c)
    cofactor = cofactor.at[:, 1, 2].set(-(a * e - b * c))

    cofactor = cofactor.at[:, 2, 0].set(b * e - c * d)
    cofactor = cofactor.at[:, 2, 1].set(-(a * e - b * c))
    cofactor = cofactor.at[:, 2, 2].set(a * d - b * b)

    # Inverse = adjugate / det
    det_expanded = det[:, None, None]  # shape (batch_size, 1, 1)
    inverse = cofactor / det_expanded

    return cofactor, inverse, det

@jit
def GLS_from_RCG_batch(RCGvec_batch):
    """
    Compute the Green–Lagrange strain tensors (GLS) from a batch of 
    right Cauchy–Green deformation tensors (RCG) represented as vectors.

    Parameters
    ----------
    RCGvec_batch : jax.numpy.ndarray
        Array of shape (batch, N, M), where each row is a vectorized form of 
        a symmetric 3×3 RCG tensor. The vectorization format is assumed 
        to be compatible with vec2ten_batch / ten2vec_batch.

    Returns
    -------
    jax.numpy.ndarray
        Array of shape (N, M) containing the vectorized GLS tensors 
        for the batch.
    """
    # Convert batch of vectorized RCG tensors to full 3×3 tensor form
    RCG_batch = vec2ten_batch(RCGvec_batch)
    
    # Compute Green–Lagrange strain: GLS = 0.5 * (RCG - I)
    GLS_batch = .5 * (RCG_batch - jnp.eye(3))
    
    # Convert batch of GLS tensors back to vectorized form
    return ten2vec_batch(GLS_batch)

@jit
def undo_6x6_scaling_batch(C_mandel_batch):
    """
    Reverses the Mandel scaling for a batch of 6×6 matrices.
    """
    C_new = C_mandel_batch
    C_new = C_new.at[:, 0:3, 3:6].set(C_mandel_batch[:, 0:3, 3:6] / jnp.sqrt(2))
    C_new = C_new.at[:, 3:6, 0:3].set(C_mandel_batch[:, 3:6, 0:3] / jnp.sqrt(2))
    C_new = C_new.at[:, 3:6, 3:6].set(C_mandel_batch[:, 3:6, 3:6] / 2.0)
    return C_new