import jax.numpy as jnp

def mod_sqrt_batch(x, a = .01):
    """
    Computes x / sqrt(x + a) elementwise.
    
    Args:
        x: array of shape (batch,) or any shape
        a: scalar or array broadcastable to x
        
    Returns:
        Array of same shape as x
    """
    return x / jnp.sqrt(x + a)

def mod_cubic_batch(x, a = .01):
    """
    Computes x / (|x| + a)^{2/3} elementwise.
    
    Args:
        x: array of shape (batch,) or any shape
        a: scalar or array broadcastable to x
        
    Returns:
        Array of same shape as x
    """
    denom = jnp.power(jnp.abs(x) + a, 2.0 / 3.0)
    return x / denom