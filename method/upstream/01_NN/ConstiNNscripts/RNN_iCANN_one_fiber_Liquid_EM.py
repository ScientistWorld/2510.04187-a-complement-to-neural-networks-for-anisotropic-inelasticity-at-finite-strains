import flax.linen as nn
import jax.numpy as jnp
from ConstiNNscripts.Cell_iCANN_one_fiber_Liquid_EM import iCANN_Liquid_EM

# === Simple Flexible RNN Module with scanning over time ===
class RNN_iCANN_Liquid_EM(nn.Module):
    iCANN_dict: dict
    dropout_rate: float = .3

    @nn.compact
    def __call__(self, x, features, initial_state, training):
        """
        Forward pass through the whole sequence.

        Args:
            x: input tensor of shape (batch_size, time_steps, input_dim)

        Returns:
            y: output tensor of shape (batch_size, time_steps, output_dim)
        """
        batch_size, _, _ = x.shape

        # Prepare initial state
        #initial_state = self.param("u0", nn.initializers.zeros, (1, initial_state.shape[-1]))
        u0 = jnp.tile(initial_state, (batch_size, 1))

        # Define the RNN cell with specified hidden dimensions and activations
        cell = iCANN_Liquid_EM(
            **self.iCANN_dict,
            training=training,
            dropout_rate=self.dropout_rate
        )

        # Create a scanned version of the RNN cell to apply over time steps
        ScannedRNN = nn.scan(
            cell.__class__,
            variable_broadcast="params",
            split_rngs={"params": False, "dropout": False},
            in_axes=(0,0),                      # Scan over first dimension (time axis)
            out_axes=0,
        )

        # Instantiate the scanned cell with same arguments
        scanned_cell = ScannedRNN(
            **self.iCANN_dict,
            training=training,
            dropout_rate=self.dropout_rate
        )

        # Transpose input to (time_steps, batch_size, input_dim) for scanning
        x_seq        = jnp.transpose(x, (1, 0, 2))
        features_seq = jnp.transpose(features, (1, 0, 2)) if features is not None else None

        # Run the scanned RNN over the input sequence
        # Outputs: final carry state and all hidden states for each time step
        _, y_seq = scanned_cell(u0, x_seq, features_seq)  # y_seq shape: (time_steps, batch_size, state_dim)

        # extract tuple
        y1_seq, y2_seq = y_seq

        # Transpose hidden states back to (batch_size, time_steps, state_dim)
        y1_seq = jnp.transpose(y1_seq, (1, 0, 2))
        y2_seq = jnp.transpose(y2_seq, (1, 0, 2))

        return y1_seq, y2_seq