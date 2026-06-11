import jax
import jax.numpy as jnp

def matrix_sqrt_newton_schulz(A: jnp.ndarray, max_iters: int = 20, tol: float = 1e-6):
    """
    Compute matrix square root with dynamic stopping criterion.
    """
    normA = jnp.linalg.norm(A, axis=(-2, -1), keepdims=True)
    Y = A / normA
    I = jnp.eye(A.shape[-1], dtype=A.dtype)
    Z = jnp.tile(I, (*A.shape[:-2], 1, 1))
    k = 0
    residual = jnp.inf

    def cond_fun(state):
        k, Y, Z, residual = state
        return jnp.logical_and(residual > tol, k < max_iters)

    def body_fun(state):
        k, Y, Z, residual = state
        Y_new = 0.5 * (Y @ (3*I - Z @ Y))
        Z_new = 0.5 * (3*I - Z @ Y) @ Z
        residual_new = jnp.linalg.norm(Y_new @ Y_new - Y @ Y, ord='fro')
        return (k+1, Y_new, Z_new, residual_new)

    # run loop
    k, Y_final, Z_final, residual_final = jax.lax.while_loop(
        cond_fun, body_fun, (k, Y, Z, residual)
    )

    sqrtA = Y_final * jnp.sqrt(normA)
    return sqrtA
