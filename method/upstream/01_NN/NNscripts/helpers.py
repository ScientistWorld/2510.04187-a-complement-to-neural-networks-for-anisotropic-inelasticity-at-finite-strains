import flax.linen as nn
import jax.numpy as jnp
from typing import Callable, Sequence, Optional

def get_activations(acts: Optional[Sequence[Callable]], n_layers: int):
    if acts is None:
        return [nn.softplus] * n_layers
    if len(acts) < n_layers:
        return list(acts) + [acts[-1]] * (n_layers - len(acts))
    return acts[:n_layers]

def linear(x):
    return x

def growth_func_1(x):
    return x - 1. - jnp.log( x )

def growth_func_2(x,a=2):
   return - jnp.pow(x, 1 - 1/a) / (1 - 1/a) + (x - 1) + 1 / (1 - 1/a)

def growth_activation(x):
    #J = x + 1.
    #return growth_func_1( J )
    return x

def vec_to_lower_triangular(
    vec: jnp.ndarray,
    diag_fn: Callable[[jnp.ndarray], jnp.ndarray] = lambda x: 1./jnp.log(2.) * nn.softplus(jnp.log(2.) * x)
) -> jnp.ndarray:
    """
    Converts a batch of vectors (batch, 6) into a batch of lower triangular matrices (batch, 3, 3).
    Applies the given activation function `diag_fn` to the diagonal entries to ensure they are positive.
    
    Each input vector represents the lower triangular matrix in the following order per sample:
        [l00, l11, l22, l10, l21, l20]
    
    The mapping to the lower triangular matrix (per sample) is:
        [[ diag_fn(l00),       0,          0],
         [     l10,      diag_fn(l11),     0],
         [     l20,          l21,     diag_fn(l22)]]
    
    Args:
        vec: jnp.ndarray of shape (batch, 6)
            Input batch of vectors representing lower triangular entries.
        diag_fn: Callable, default jax.nn.softplus
            Activation function applied to diagonal entries to enforce positivity.
    
    Returns:
        mats: jnp.ndarray of shape (batch, 3, 3)
            Batch of lower triangular matrices.
    """
    # Extract components and apply diag_fn to diagonals
    l00 = diag_fn(vec[:, 0])
    l11 = diag_fn(vec[:, 1])
    l22 = diag_fn(vec[:, 2])
    l10 = vec[:, 3]
    l21 = vec[:, 4]
    l20 = vec[:, 5]

    # Stack into lower triangular matrix, column-wise
    mats = jnp.stack([
        jnp.stack([l00, jnp.zeros_like(l00), jnp.zeros_like(l00)], axis=-1),
        jnp.stack([l10,              l11,    jnp.zeros_like(l00)], axis=-1),
        jnp.stack([l20,              l21,                l22],    axis=-1)
    ], axis=1)
    
    return mats

def vec_to_lower_triangular_vol_iso(
    sca: jnp.ndarray,
    vec: jnp.ndarray,
    diag_fn: Callable[[jnp.ndarray], jnp.ndarray] = lambda x: 1./jnp.log(2.) * nn.softplus(jnp.log(2.) * x)
):
    """
    Volumetric - isochoric version of vec_to_lower_triangular

    Converts a batch of vectors (batch, 6) into a batch of lower triangular matrices (batch, 3, 3).
    Applies the given activation function `diag_fn` to the diagonal entries to ensure they are positive.
    
    Each input vector represents the lower triangular matrix in the following order per sample:
        [l00, l11, l22, l10, l21, l20]
    
    The mapping to the lower triangular matrix (per sample) is:
        [[ diag_fn(l11),       0,          0],
         [     l10,      diag_fn(l22),     0],
         [     l20,          l21,     1./(diag_fn(l11)*diag_fn(l22))]]
    
    Args:
        vec: jnp.ndarray of shape (batch, 6)
            Input batch of vectors representing lower triangular entries.
        diag_fn: Callable, default jax.nn.softplus
            Activation function applied to diagonal entries to enforce positivity.
    
    Returns:
        mats: jnp.ndarray of shape (batch, 3, 3)
            Batch of lower triangular matrices.
    """
    det = diag_fn(sca)

    # Extract components and apply diag_fn to diagonals
    l11 = diag_fn(vec[:, 0])
    l22 = diag_fn(vec[:, 1])
    l10 = vec[:, 2]
    l21 = vec[:, 3]
    l20 = vec[:, 4]

    # Stack into lower triangular matrix, column-wise
    mats = jnp.stack([
        jnp.stack([l11, jnp.zeros_like(l11), jnp.zeros_like(l11)], axis=-1),
        jnp.stack([l10,              l22,    jnp.zeros_like(l11)], axis=-1),
        jnp.stack([l20,              l21,                1./(l11*l22)],    axis=-1)
    ], axis=1)
    
    return mats, det