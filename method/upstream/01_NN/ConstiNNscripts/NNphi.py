import jax.numpy as jnp
import flax.linen as nn
from NNscripts.monoICNN import monoICNN_MLP
from typing import Callable, Sequence, Optional

class NNphi(nn.Module):
    """
    Non-default Arguments of Mono Network
    """
    hidden_f_dims: Sequence[int]
    activations_f: Sequence[Callable]

    """
    Non-default Arguments of Input Convex Neural Network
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
        Initialize the neural network to compute the dual potential
        """
        self.monoICNN = monoICNN_MLP(
            hidden_f_dims=self.hidden_f_dims,
            activations_f=self.activations_f,
            output_dim_Mono=1,
            hidden_u_dims=self.hidden_u_dims,
            activations_u=self.activations_u,
            hidden_y_dims=self.hidden_y_dims,
            activations_y=self.activations_y,
            output_dim_ICNN=self.output_dim_ICNN,
            hidden_x_dims=self.hidden_x_dims,
            activations_x=self.activations_x,
            dropout_rate=self.dropout_rate
        )

    def __call__(self,
                 inputs_convex: jnp.ndarray,
                 inputs_non_convex: Optional[jnp.ndarray] = None,
                 training: bool = True ) -> jnp.ndarray:

        # Define the convex potential as a pure function of inputs (parameters are fixed)
        def phi_fun(convex_part, non_convex_part):
            p = self.monoICNN(y=convex_part, x=non_convex_part, training=training)
            return p.squeeze()

        return phi_fun(inputs_convex, inputs_non_convex)