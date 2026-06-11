import jax.numpy as jnp
import flax.linen as nn
from typing import Callable, Sequence, Optional
from NNscripts.ICNN import ICNN_MLP
from NNscripts.Additional_Networks import Centered_Layer
from NNscripts.helpers import get_activations, linear

class monotonic_Layer(nn.Module):
    """ An monotonic Layer """
    features: int
    activation: Callable
    kernel_init: Callable = nn.initializers.uniform(scale=0.0001)
    bias_init: Callable = nn.initializers.zeros
    use_bias: bool = True

    @nn.compact
    def __call__(self, p: jnp.ndarray, f: jnp.ndarray, r: Optional[jnp.ndarray] = None) -> jnp.ndarray:
        input_p_dim = p.shape[-1]
        input_f_dim = f.shape[-1]

        wp = self.param("kernel_p", self.kernel_init, (input_p_dim, self.features))

        wf = self.param("kernel_f", self.kernel_init, (input_f_dim, self.features))

        out = jnp.dot(p, wp) + jnp.dot(f, wf)

        bias = 0.0

        if r is not None:
            input_r_dim = r.shape[-1]
            wr = self.param("kernel_r", self.kernel_init, (input_r_dim, self.features))
            bias += jnp.dot(r, wr)

        if self.use_bias:
            b = self.param("bias", self.bias_init, (self.features,))
            bias += b
        
        return self.activation(out + bias) - self.activation(bias)

class monotonic_0Layer(nn.Module):
    """ First monotonic Layer """
    features: int
    activation: Callable
    kernel_init: Callable = nn.initializers.uniform(scale=0.0001)
    bias_init: Callable = nn.initializers.zeros
    use_bias: bool = True

    @nn.compact
    def __call__(self, f: jnp.ndarray, r: Optional[jnp.ndarray] = None) -> jnp.ndarray:
        input_f_dim = f.shape[-1]

        wf = self.param("kernel_f", self.kernel_init, (input_f_dim, self.features))

        out = jnp.dot(f, wf)

        bias = 0.0

        if r is not None:
            input_r_dim = r.shape[-1]
            wr = self.param("kernel_r", self.kernel_init, (input_r_dim, self.features))
            bias += jnp.dot(r, wr)

        if self.use_bias:
            b = self.param("bias", self.bias_init, (self.features,))
            bias += b
        
        return self.activation(out + bias) - self.activation(bias)

class monotonic_MLP(nn.Module):
    hidden_f_dims: Sequence[int]
    activations_f: Sequence[Callable]
    output_dim: int
    output_activation: Callable = linear
    hidden_u_dims: Optional[Sequence[int]] = None
    activations_u: Optional[Sequence[Callable]] = None
    dropout_rate: float = .3

    @nn.compact
    def __call__(self, 
                f: jnp.ndarray, 
                u: Optional[jnp.ndarray] = None,
                training: bool = True) -> jnp.ndarray:
        
        # check architecture
        if u is not None and len(self.hidden_f_dims) != len(self.hidden_u_dims):
            raise ValueError("hidden dims in monotonic must have same length if u is used")
        
        # get activations
        acts_f = get_activations(self.activations_f, len(self.hidden_f_dims))
        acts_u = get_activations(self.activations_u, len(self.hidden_u_dims)) if u is not None else []

        # Initial value for r
        p = jnp.zeros_like(f)
        r = u

        for i, (dim_f, act_f) in enumerate(zip(self.hidden_f_dims, acts_f)):
            if u is not None:
                dim_u = self.hidden_u_dims[i]
                act_u = acts_u[i]

                # u -> f path
                r2p = nn.relu(nn.Dense(features=p.shape[-1], kernel_init=nn.initializers.uniform(scale=0.01), bias_init=nn.initializers.ones)(r))
                r2f = nn.relu(nn.Dense(features=f.shape[-1], kernel_init=nn.initializers.uniform(scale=0.01), bias_init=nn.initializers.ones)(r))

                # Hadamard product
                pr = p * r2p
                fr = f * r2f

                # f - path
                if i == 0:
                    p = monotonic_0Layer(features=dim_f, activation=act_f)(fr, r)
                else:
                    p = monotonic_Layer(features=dim_f, activation=act_f)(pr, fr, r)

                # u - path
                r = Centered_Layer(features=dim_u, activation=act_u)(r)

                # Dropout
                p = nn.Dropout(rate = self.dropout_rate, deterministic=not training)(p)
                r = nn.Dropout(rate = self.dropout_rate, deterministic=not training)(r)

            else:
                # no u -> no r transformation
                if i == 0:
                    p = monotonic_0Layer(features=dim_f, activation=act_f)(f, None)
                else:
                    p = monotonic_Layer(features=dim_f, activation=act_f)(p, f, None)

                # Dropout
                p = nn.Dropout(rate = self.dropout_rate, deterministic=not training)(p)

        if u is not None:
            # last x -> y path
            r2p = nn.relu(nn.Dense(features=p.shape[-1], kernel_init=nn.initializers.uniform(scale=0.01), bias_init=nn.initializers.ones)(r))
            r2f = nn.relu(nn.Dense(features=f.shape[-1], kernel_init=nn.initializers.uniform(scale=0.01), bias_init=nn.initializers.ones)(r))

            # Hadamard product
            pr = p * r2p
            fr = f * r2f

            p = monotonic_Layer(features=self.output_dim, activation=self.output_activation)(pr, fr, r)
        else:
            p = monotonic_Layer(features=self.output_dim, activation=self.output_activation)(p, f, None)
        
        return p

class monoICNN_MLP(nn.Module):    
    """
    Non-default Arguments of Mono Network
    """
    hidden_f_dims: Sequence[int]
    activations_f: Sequence[Callable]
    output_dim_Mono: int

    """
    Arguments of Input Convex Neural Network
    """
    hidden_y_dims: Sequence[int]
    activations_y: Sequence[Callable]
    output_dim_ICNN: int

    """
    Default Arguments of both
    """
    hidden_u_dims: Optional[Sequence[int]] = None
    activations_u: Optional[Sequence[Callable]] = None
    hidden_x_dims: Optional[Sequence[int]] = None
    activations_x: Optional[Sequence[Callable]] = None
    dropout_rate: float = .3

    def setup(self):
        """
        Initialize the internal ICNN model that computes the convex dual potential.
        """
        self.omega = ICNN_MLP(
            hidden_y_dims=self.hidden_y_dims,
            hidden_x_dims=self.hidden_x_dims,
            activations_y=self.activations_y,
            activations_x=self.activations_x,
            output_dim=self.output_dim_ICNN,
            output_activation=nn.relu,
            dropout_rate=self.dropout_rate
        )

        """
        Initialize the internal monotonic model that computes the monotonic dual potential.
        """
        self.phi = monotonic_MLP(
            hidden_f_dims=self.hidden_f_dims,
            hidden_u_dims=self.hidden_u_dims,
            activations_f=self.activations_f,
            activations_u=self.activations_u,
            output_dim=self.output_dim_Mono,
            dropout_rate=self.dropout_rate
        )

    def __call__(self,
                 y: jnp.ndarray,
                 x: Optional[jnp.ndarray] = None,
                 training: bool = True ) -> jnp.ndarray:

        # Define the convex potential as a pure function of inputs (parameters are fixed)
        f, u = self.omega(y=y, x=x, training=training)
        
        # Define the monotonic potential as a pure function of the outputs of the convex potential (parameters are fixed)
        phi = self.phi(f=f, u=u, training=training)
        
        return phi