import flax.linen as nn
import jax.numpy as jnp
from typing import Sequence, Callable, Optional
from NNscripts.helpers import get_activations
from NNscripts.Additional_Networks import Centered_Layer

def varphi1(z, eps=1e-12):
    """
    varphi1(z) = (e^z - 1) / z
    z ≈ 0 according to L'Hôpital = 1.0.
    
    Args:
        z: jnp.ndarray
    Returns:
        jnp.ndarray
    """
    return jnp.where(jnp.abs(z) > eps, (jnp.exp(z) - 1) / z, 1.0)

class LiquidSubCell(nn.Module):
    """
    Liquid Sub Cell exploiting exponential time differencing method (ETD1)
    https://doi.org/10.1006/jcph.2002.6995
    """
    hidden_source_dims: Sequence[int]
    hidden_alpha_dims: Sequence[int]
    state_dim: int
    activations_source: Optional[Sequence[Callable]] = None
    activations_alpha: Optional[Sequence[Callable]] = None

    @nn.compact
    def __call__(self, carry, x, dt):
        u_prev = carry

        # source network
        z    = jnp.concatenate([x, u_prev], axis=-1)
        acts = get_activations(self.activations_source, len(self.hidden_source_dims))
        for dim, act in zip(self.hidden_source_dims, acts):
            #z = nn.Dense(dim)(z)
            #z = act(z)
            z = Centered_Layer(features=dim, activation=act)(z)
        #f = nn.Dense(self.state_dim)(z)
        f = Centered_Layer(features=self.state_dim, activation=lambda x:x)(z)

        # Learnable alpha
        z    = jnp.concatenate([x, u_prev], axis=-1)
        acts = get_activations(self.activations_alpha, len(self.hidden_alpha_dims))
        for dim, act in zip(self.hidden_alpha_dims, acts):
            #z = nn.Dense(dim)(z)
            #z = act(z)
            z = Centered_Layer(features=dim, activation=act)(z)
        #alpha = nn.softplus(nn.Dense(self.state_dim)(z))
        alpha = Centered_Layer(features=self.state_dim, activation=nn.relu)(z)
        alpha *= dt

        u_new = jnp.exp(-alpha) * u_prev + dt * varphi1(-alpha) * f
        return u_new