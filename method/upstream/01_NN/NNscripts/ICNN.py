import jax.numpy as jnp
import flax.linen as nn
from typing import Callable, Sequence, Optional
from NNscripts.helpers import get_activations
from NNscripts.Additional_Networks import Centered_Layer

class ICNN_Layer(nn.Module):
    """ An ICNN Layer """
    features: int
    activation: Callable
    kernel_init: Callable = nn.initializers.uniform(scale=0.01)
    bias_init: Callable = nn.initializers.zeros
    use_bias: bool = True

    @nn.compact
    def __call__(self, z: jnp.ndarray, y: jnp.ndarray, u: Optional[jnp.ndarray] = None) -> jnp.ndarray:
        input_z_dim = z.shape[-1]
        input_y_dim = y.shape[-1]

        wz = self.param("kernel_z", self.kernel_init, (input_z_dim, self.features))

        wy = self.param("kernel_y", self.kernel_init, (input_y_dim, self.features))

        out = jnp.dot(z, wz) + jnp.dot(y, wy)

        bias = 0.0

        if u is not None:
            input_u_dim = u.shape[-1]
            wu   = self.param("kernel_u", self.kernel_init, (input_u_dim, self.features))
            bias += jnp.dot(u, wu)

        if self.use_bias:
            b = self.param("bias", self.bias_init, (self.features,))
            bias += b

        return self.activation(out + bias) - self.activation(bias) 
        
class ICNN_0Layer(nn.Module):
    """ First hidden ICNN Layer """
    features: int
    activation: Callable
    kernel_init: Callable = nn.initializers.uniform(scale=0.01)
    bias_init: Callable = nn.initializers.zeros
    use_bias: bool = True

    @nn.compact
    def __call__(self, y: jnp.ndarray, u: Optional[jnp.ndarray] = None) -> jnp.ndarray:
        input_y_dim = y.shape[-1]

        wy = self.param("kernel_y", self.kernel_init, (input_y_dim, self.features))

        out = jnp.dot(y, wy)

        bias = 0.0

        if u is not None:
            input_u_dim = u.shape[-1]
            wu   = self.param("kernel_u", self.kernel_init, (input_u_dim, self.features))
            bias += jnp.dot(u, wu)

        if self.use_bias:
            b = self.param("bias", self.bias_init, (self.features,))
            bias += b

        return self.activation(out + bias) - self.activation(bias) 
        
"""
    Input Convex Neural Network
"""
class ICNN_MLP(nn.Module):
    hidden_y_dims: Sequence[int]
    activations_y: Sequence[Callable]
    output_dim: int
    output_activation: Callable
    hidden_x_dims: Optional[Sequence[int]] = None
    activations_x: Optional[Sequence[Callable]] = None
    dropout_rate: float = .3

    @nn.compact
    def __call__(self, 
                y: jnp.ndarray,
                x: Optional[jnp.ndarray] = None,
                training: bool = True) -> jnp.ndarray:
        
        # check architecture
        if x is not None and len(self.hidden_y_dims) != len(self.hidden_x_dims):
            raise ValueError("hidden dims in ICNN must have same length if x is used")
        
        # get activations
        acts_y = get_activations(self.activations_y, len(self.hidden_y_dims))
        acts_x = get_activations(self.activations_x, len(self.hidden_x_dims)) if x is not None else []

        # Initial value for u
        z = jnp.zeros_like(y)
        u = x

        for i, (dim_y, act_y) in enumerate(zip(self.hidden_y_dims, acts_y)):
            if x is not None:
                dim_x = self.hidden_x_dims[i]
                act_x = acts_x[i]

                # x -> y path
                u2z = nn.relu(nn.Dense(features=z.shape[-1], kernel_init=nn.initializers.uniform(scale=0.01), bias_init=nn.initializers.ones)(u))
                u2y = nn.relu(nn.Dense(features=y.shape[-1], kernel_init=nn.initializers.uniform(scale=0.01), bias_init=nn.initializers.ones)(u))

                # Hadamard product
                zu = z * u2z
                yu = y * u2y

                # y - path
                if i == 0:
                    z = ICNN_0Layer(features=dim_y, activation=act_y)(yu, u)
                else:
                    z = ICNN_Layer(features=dim_y, activation=act_y)(zu, yu, u)

                # x - path
                u = Centered_Layer(features=dim_x, activation=act_x)(u)

                # Dropout
                z = nn.Dropout(rate = self.dropout_rate, deterministic=not training)(z)
                u = nn.Dropout(rate = self.dropout_rate, deterministic=not training)(u)

            else:
                # no x -> no u transformation
                if i == 0:
                    z = ICNN_0Layer(features=dim_y, activation=act_y)(y, None)
                else:
                    z = ICNN_Layer(features=dim_y, activation=act_y)(z, y, None)
                
                # Dropout
                z = nn.Dropout(rate = self.dropout_rate, deterministic=not training)(z)

        if x is not None:
            # last x -> y path
            u2z = nn.relu(nn.Dense(features=z.shape[-1], kernel_init=nn.initializers.uniform(scale=0.01), bias_init=nn.initializers.ones)(u))
            u2y = nn.relu(nn.Dense(features=y.shape[-1], kernel_init=nn.initializers.uniform(scale=0.01), bias_init=nn.initializers.ones)(u))

            # Hadamard product
            zu = z * u2z
            yu = y * u2y

            f = ICNN_Layer(features=self.output_dim, activation=self.output_activation)(zu, yu, u)

        else:
            f = ICNN_Layer(features=self.output_dim, activation=self.output_activation)(z, y, None)
        
        return f, u