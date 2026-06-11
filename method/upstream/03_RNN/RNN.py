import flax.linen as nn
import jax.numpy as jnp
from typing import Sequence, Callable, Optional

# === Utility function to get activation functions for each layer ===
def get_activations(acts: Optional[Sequence[Callable]], n_layers: int):
    """
    Returns a list of activation functions, one for each layer.
    If no activations are provided, defaults to ReLU for all layers.
    If fewer activations are provided than layers, the last activation is repeated.
    """
    if acts is None:
        return [nn.relu] * n_layers
    if len(acts) < n_layers:
        return list(acts) + [acts[-1]] * (n_layers - len(acts))
    return acts[:n_layers]

# === Flexible RNN Cell Module ===
class RNNCell(nn.Module):
    hidden_dims: Sequence[int]           # List with number of units for each hidden Dense layer
    state_dim: int                       # Dimension of the hidden state (output of this cell)
    activations: Optional[Sequence[Callable]] = None  # Activation functions for each hidden layer

    @nn.compact
    def __call__(self, carry, x):
        """
        Single RNN cell step.

        Args:
            carry: previous hidden state (shape: [batch_size, state_dim])
            x: current input (shape: [batch_size, input_dim])

        Returns:
            new_carry: updated hidden state (shape: [batch_size, state_dim])
            output: same as new_carry, for convenience
        """
        h_prev = carry

        # Concatenate input and previous hidden state
        x = jnp.concatenate([x, h_prev], axis=-1)

        # Get activation functions for all hidden layers
        acts = get_activations(self.activations, len(self.hidden_dims))

        # Pass through the hidden Dense layers with activations
        for dim, act in zip(self.hidden_dims, acts):
            x = nn.Dense(dim)(x)  # Dense layer with 'dim' units
            x = act(x)            # Activation function

        # Final Dense layer outputs the new hidden state of size `state_dim`
        x = nn.Dense(self.state_dim)(x)

        # Return new carry (hidden state) and output (same here)
        return x, x

# === Simple Flexible RNN Module with scanning over time ===
class SimpleFlexibleRNN(nn.Module):
    rnn_hidden_dims: Sequence[int]               # Hidden layer sizes for the RNN cell
    state_dim: int = 64                          # Dimension of hidden state
    output_dim: int = 6                          # Dimension of the final output per timestep
    activations: Optional[Sequence[Callable]] = None  # Activations for hidden layers

    @nn.compact
    def __call__(self, x):
        """
        Forward pass through the whole sequence.

        Args:
            x: input tensor of shape (batch_size, time_steps, input_dim)

        Returns:
            y: output tensor of shape (batch_size, time_steps, output_dim)
        """
        batch_size, time_steps, input_dim = x.shape

        # Initialize hidden state with zeros for all batches
        h0 = jnp.zeros((batch_size, self.state_dim))

        # Define the RNN cell with specified hidden dimensions and activations
        cell = RNNCell(
            hidden_dims=self.rnn_hidden_dims,
            state_dim=self.state_dim,
            activations=self.activations,
        )

        # Create a scanned version of the RNN cell to apply over time steps
        ScannedRNN = nn.scan(
            cell.__class__,
            variable_broadcast="params",    # Share parameters across time steps
            split_rngs={"params": False},   # Do not split RNG for parameters
            in_axes=0,                      # Scan over first dimension (time axis)
            out_axes=0,
        )

        # Instantiate the scanned cell with same arguments
        scanned_cell = ScannedRNN(
            hidden_dims=self.rnn_hidden_dims,
            state_dim=self.state_dim,
            activations=self.activations,
        )

        # Transpose input to (time_steps, batch_size, input_dim) for scanning
        x_seq = jnp.transpose(x, (1, 0, 2))

        # Run the scanned RNN over the input sequence
        # Outputs: final carry state and all hidden states for each time step
        _, h_seq = scanned_cell(h0, x_seq)  # h_seq shape: (time_steps, batch_size, state_dim)

        # Transpose hidden states back to (batch_size, time_steps, state_dim)
        h_seq = jnp.transpose(h_seq, (1, 0, 2))

        # Apply output layer (Dense) independently on each time step's hidden state
        y = nn.Dense(self.output_dim)(h_seq)  # shape: (batch_size, time_steps, output_dim)

        return y