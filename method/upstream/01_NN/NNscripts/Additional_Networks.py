import jax.numpy as jnp
import flax.linen as nn
from typing import Callable

class Centered_Layer(nn.Module):
    features: int
    activation: Callable = nn.relu
    use_bias: bool = True
    kernel_init: Callable = nn.initializers.lecun_normal()
    bias_init: Callable = nn.initializers.zeros

    @nn.compact
    def __call__(self, x):
        kernel = self.param('kernel', self.kernel_init, (x.shape[-1], self.features))
        y = jnp.dot(x, kernel)
        
        if self.use_bias:
            bias = self.param('bias', self.bias_init, (self.features,))
            y += bias
            return self.activation(y) - self.activation(bias)
        else:
            return self.activation(y)
        
class Centered_Pos_Layer(nn.Module):
    features: int
    activation: Callable = nn.relu
    use_bias: bool = True
    kernel_init: Callable = nn.initializers.lecun_normal()
    bias_init: Callable = nn.initializers.zeros
    weight_func: Callable = nn.softplus

    @nn.compact
    def __call__(self, x):
        kernel = self.param('kernel', self.kernel_init, (x.shape[-1], self.features))
        kernel = self.weight_func(kernel)
        y = jnp.dot(x, kernel)
        
        if self.use_bias:
            bias = self.param('bias', self.bias_init, (self.features,))
            y += bias
            return self.activation(y) - self.activation(bias)
        else:
            return self.activation(y)