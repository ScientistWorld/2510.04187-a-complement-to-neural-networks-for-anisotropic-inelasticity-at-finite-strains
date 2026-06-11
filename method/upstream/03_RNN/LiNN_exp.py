import jax.numpy as jnp
import flax.linen as nn
from typing import Sequence, Callable, Optional
from LiNN import get_activations, Centered_Layer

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

# === LiquidCell (Single step) ===
class LiquidCell(nn.Module):
    """
    Liquid Sub Cell exploiting the forward Euler Method (fEM)
    """
    hidden_source_dims: Sequence[int]
    hidden_alpha_dims: Sequence[int]
    state_dim: int
    dt: float
    activations_source: Optional[Sequence[Callable]] = None
    activations_alpha: Optional[Sequence[Callable]] = None

    @nn.compact
    def __call__(self, carry, x):
        # extract carry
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
        alpha *= self.dt

        u_new = jnp.exp(-alpha) * u_prev + self.dt * varphi1(-alpha) * f

        return u_new, u_new

# === Full LiquidNN with scanning ===
class LiquidNN(nn.Module):
    hidden_source_dims: Sequence[int]
    hidden_alpha_dims: Sequence[int]
    state_dim: int
    output_dim: int
    dt: float = 0.05
    activations_source: Optional[Sequence[Callable]] = None
    activations_alpha: Optional[Sequence[Callable]] = None

    @nn.compact
    def __call__(self, x):
        # x: (batch, time, input_dim)
        batch_size, time_steps, _ = x.shape
        #u0 = jnp.zeros((batch_size, self.state_dim))
        u0 = self.param("u0", nn.initializers.zeros, (1, self.state_dim))
        u0 = jnp.tile(u0, (batch_size, 1))  # expand to match batch size

        # Define scanned RNN
        Scanned = nn.scan(
            LiquidCell,
            variable_broadcast="params",
            split_rngs={"params": False},
            in_axes=0,
            out_axes=0,
        )

        scanned_cell = Scanned(
            hidden_source_dims=self.hidden_source_dims,
            hidden_alpha_dims=self.hidden_alpha_dims,
            state_dim=self.state_dim,
            dt=self.dt,
            activations_source=self.activations_source,
            activations_alpha=self.activations_alpha
        )

        # (time, batch, input)
        x_t = jnp.transpose(x, (1, 0, 2))
        _, u_seq = scanned_cell(u0, x_t)
        u_seq = jnp.transpose(u_seq, (1, 0, 2))  # (batch, time, state)

        y = nn.Dense(self.output_dim)(u_seq)
        return y