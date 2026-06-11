import jax.numpy as jnp
import flax.linen as nn
from jax import grad
from jax.lax import stop_gradient
from NNscripts.ICNN import ICNN_MLP
from NNscripts.helpers import growth_activation
from typing import Callable, Sequence, Optional

class NNpsi(nn.Module):
    """
    NNpsi: Neural network computing a convex energy potential via an ICNN,
    then subtracting a fixed gradient contribution w.r.t. the convex inputs.

    Internally, this module uses an Input Convex Neural Network (ICNN)
    that accepts:
      - inputs_convex: features constrained by convexity
      - inputs_non_convex: optional additional features without convexity constraint

    Forward pass:
      - computes the potential psi(inputs) using the ICNN
      - computes the gradient of psi w.r.t. the convex inputs evaluated at zero (fixed baseline)
      - returns psi minus the inner product of this fixed gradient and the actual convex inputs
        (effectively normalizing the convex part, but keeping the non-convex part as is)
    """
    hidden_dims_convex: Sequence[int]
    activations_convex: Sequence[Callable]
    output_activation: Callable
    pos_J: Sequence[int]
    activation_growth: Optional[Callable] = growth_activation
    hidden_dims_non_convex: Optional[Sequence[int]] = None
    activations_non_convex: Optional[Sequence[Callable]] = None
    dropout_rate: float = .3

    def setup(self):
        """
        Initialize the internal ICNN model that computes the convex potential psi.
        """
        self.ICNN = ICNN_MLP(
            hidden_y_dims=self.hidden_dims_convex,
            hidden_x_dims=self.hidden_dims_non_convex,
            activations_y=self.activations_convex,
            activations_x=self.activations_non_convex,
            output_dim=1,
            output_activation=self.output_activation,
            dropout_rate=self.dropout_rate
        )

        """
        Initialize a parameter for the volumetric growth condition
        """
        #self.w_growth = self.param(
        #    'kernel_w_growth',                   # name
        #    nn.initializers.uniform(scale=0.01), # initializer
        #    ()                                   # shape: scalar
        #)

    def __call__(self,
                 inputs_convex: jnp.ndarray,
                 inputs_non_convex: Optional[jnp.ndarray] = None,
                 training: bool = True) -> jnp.ndarray:
        """
        Forward pass computing:
            psi(inputs) - ⟨fixed_grad_convex, inputs_convex⟩

        Args:
            inputs_convex: array of convex inputs, shape [batch_size, dim_convex]
            pos_J: psoitions of determinant inputs for growth condition in inputs_convex
            inputs_non_convex: optional array of non-convex inputs, shape [batch_size, dim_non_convex]

        Returns:
            A scalar per batch element after subtracting the fixed gradient contribution.
        """

        # Define the convex potential as a pure function of inputs (parameters are fixed)
        def psi_fun(convex_part, non_convex_part):
            f, _ = self.ICNN(y=convex_part, x=non_convex_part, training=training)
            return f.squeeze()

        # Compute the potential psi at the actual inputs
        psi_val = psi_fun(inputs_convex, inputs_non_convex)

        # Compute growth condition
        psi_growth = self.activation_growth(inputs_convex[jnp.array(self.pos_J)]) if self.pos_J is not None else 0.

        return psi_val + (1e-4) * jnp.sum(psi_growth)