import jax.numpy as jnp
from jax import jit

@jit
def deviatoric(A):
    """
    Computes the deviatoric part of a 3x3 matrix or a batch of 3x3 matrices.
    
    Args:
        A: array of shape (3,3) or (batch,3,3)
        
    Returns:
        Deviatoric part of A, same shape as A.
    """
    # Compute trace
    tr = jnp.trace(A, axis1=-2, axis2=-1)  # shape: (batch,) or ()
    
    # Compute mean part: (1/3) * trace * identity
    mean_part = (tr[..., None, None] / 3.0) * jnp.eye(3)
    
    # Deviatoric part
    dev = A - mean_part
    
    return dev, tr

@jit
def deviatoric_vec(A_vec):
    """
    Computes the deviatoric part of a symmetric 3x3 matrix in Vector notation.
    
    Args:
        A_vec: array of shape (6,) or (batch,6)
               Voigt notation: [A11, A22, A33, A12, A13, A23]
        
    Returns:
        dev_vec: Deviatoric part in Voigt notation, same shape as A_vec.
        tr: Trace of the matrix, shape () or (batch,)
    """
    # Extract diagonal components
    diag = A_vec[..., :3]  # shape (...,3)
    
    # Compute trace
    tr = jnp.sum(diag, axis=-1)  # shape () or (batch,)
    
    # Compute mean part
    mean = tr[..., None] / 3.0  # shape (...,1)
    
    # Subtract mean from diagonal
    dev_diag = diag - mean  # shape (...,3)
    
    # Off-diagonal components stay the same
    dev_offdiag = A_vec[..., 3:]  # shape (...,3)
    
    # Combine back into Voigt notation
    dev_vec = jnp.concatenate([dev_diag, dev_offdiag], axis=-1)  # shape (...,6)
    
    return dev_vec, tr