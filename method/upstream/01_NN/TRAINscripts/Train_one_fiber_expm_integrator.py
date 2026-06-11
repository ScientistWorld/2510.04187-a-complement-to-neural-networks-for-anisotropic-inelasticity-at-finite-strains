"""
Training script for an RNN model with iCANN explicit exponential integrator scheme.
Includes:
- creation of training state
- loss computation
- single training step (JIT-compiled)
- training loop with tracking of best parameters
"""

import jax.numpy as jnp
from jax import jit, value_and_grad
from jax.random import split, PRNGKey
from flax.training import train_state
import optax

from ConstiNNscripts.RNN_iCANN_one_fiber_expm_integrator import RNN_iCANN_expm_integrator
from NNscripts.apply_constraints import apply_positive_constraints

# -----------------------------------------------------------------------------
# Create initial training state
# -----------------------------------------------------------------------------
def createTrainState(rng: PRNGKey,
                        model_dict: dict,
                        inputs: jnp.ndarray,
                        features: jnp.ndarray,
                        initial_state: jnp.ndarray,
                        learning_rate: float = 1e-3,
                        dropout_rate: float = .3,
                        clip_norm: float = 1e-3):
    """
    Initializes the model parameters and creates the Flax TrainState.

    Args:
        rng: PRNGKey for random initialization.
        model_dict: Dictionary of model hyperparameters for the RNN cell.
        inputs: Example input tensor (batch, time, input_dim) for shape inference.
        features: Additional feature tensor passed to the model.
        initial_state: Initial hidden state of shape (1, state_dim).
        learning_rate: Learning rate for Adam optimizer.
        dropout_rate: Rate for Dropout during training
        clip_norm: Clipping norm of gradient

    Returns:
        state: Flax TrainState containing model parameters and optimizer state.
        variables: Full model variables dict (e.g., useful for mutable states).
    """
    # Create RNN model instance
    model = RNN_iCANN_expm_integrator(iCANN_dict=model_dict,dropout_rate=dropout_rate)

    # Split RNG for parameter initialization and dropout
    rng, init_rng = split(rng)

    # Initialize parameters and other variables
    variables = model.init(
        {"params": init_rng, "dropout": rng},
        inputs,
        features=features,
        initial_state=initial_state,
        training=False,
    )
    params = variables["params"]

    # Setup optimizer with gradient clipping
    optimizer = optax.chain(
        optax.clip_by_global_norm(clip_norm),
        optax.adam(learning_rate)
    )

    # Create and return training state
    return train_state.TrainState.create(
        apply_fn=model.apply,
        params=params,
        tx=optimizer
    ), variables


# -----------------------------------------------------------------------------
# Compute loss function
# -----------------------------------------------------------------------------
def compute_loss(params: dict,
                 apply_fn,
                 inputs: jnp.ndarray,
                 features: jnp.ndarray,
                 targets: jnp.ndarray,
                 initial_state: jnp.ndarray,
                 rng: PRNGKey,
                 eps: float = 1e-8) -> jnp.ndarray:
    """
    Computes normalized mean squared error between predictions and targets.

    Args:
        params: Model parameters.
        apply_fn: Model's apply function.
        inputs: Input tensor (batch, time, input_dim).
        features: Additional feature tensor.
        targets: Target tensor (batch, time, output_dim).
        initial_state: Initial hidden state.
        rng: PRNGKey for dropout.
        eps: Small constant to avoid division by zero.

    Returns:
        Scalar loss value.
    """
    # Apply model in training mode
    y_pred = apply_fn(
        {"params": params},
        inputs,
        features=features,
        initial_state=initial_state,
        training=True,
        rngs={"dropout": rng}
    )

    # Compute mean squared error (and normalize by variance in targets)
    loss = jnp.mean((y_pred[:,:,0:2] - targets[:,:,0:2]) ** 2)

    return loss


# -----------------------------------------------------------------------------
# Single training step (JIT compiled)
# -----------------------------------------------------------------------------
@jit
def train_step(state: train_state.TrainState,
               inputs: jnp.ndarray,
               features: jnp.ndarray,
               targets: jnp.ndarray,
               initial_state: jnp.ndarray,
               rng: PRNGKey):
    """
    Performs a single optimization step.

    Args:
        state: Current training state.
        inputs: Input tensor.
        features: Additional features.
        targets: Target tensor.
        initial_state: Initial hidden state.
        rng: PRNGKey for dropout.

    Returns:
        Updated training state and computed loss.
    """
    # Compute loss and gradients w.r.t. parameters
    loss, grads = value_and_grad(compute_loss, argnums=0)(
        state.params, state.apply_fn, inputs, features, targets, initial_state, rng
    )

    # Apply gradients to update parameters
    state = state.apply_gradients(grads=grads)

    return state, loss


# -----------------------------------------------------------------------------
# Conduct single training step and apply constraints on weights
# -----------------------------------------------------------------------------
def constrained_train_step(state: train_state.TrainState,
                           *args, **kwargs):
    """
    Performs a single training step followed by constraint enforcement.

    This function wraps the standard train_step by:
    - Computing gradients and updating parameters
    - Applying custom parameter constraints (e.g., forcing selected kernels to be positive)

    Args:
        state: Current training state (Flax TrainState).
        *args, **kwargs: Additional arguments passed directly to train_step 
                         (e.g., inputs, features, targets, initial_state, rng).

    Returns:
        state: Updated training state after gradient step and constraint application.
        loss: Computed loss value for this step.
    """
    # Perform standard training step (computes gradients and updates parameters)
    state, loss = train_step(state, *args, **kwargs)

    # Apply custom constraints to parameters (e.g., force selected kernels to be ≥ 0)
    state = state.replace(params=apply_positive_constraints(state.params))

    return state, loss


# -----------------------------------------------------------------------------
# Training loop
# -----------------------------------------------------------------------------
def train_model(rng: PRNGKey,
                model_dict: dict,
                inputs: jnp.ndarray,
                features: jnp.ndarray,
                targets: jnp.ndarray,
                learning_rate: float = 1e-3,
                dropout_rate: float = .3,
                clip_norm: float = 1e-3,
                num_epochs: int = 1000):
    """
    Trains the RNN model over multiple epochs.

    Args:
        rng: PRNGKey for randomness.
        model_dict: Dictionary with RNN cell hyperparameters.
        inputs: Input tensor (batch, time, input_dim).
        features: Additional feature tensor.
        targets: Target tensor (batch, time, output_dim).
        learning_rate: Learning rate for Adam optimizer.
        dropout_rate: Rate for Dropout during training
        clip_norm: Clipping norm of gradient
        num_epochs: Number of training epochs.

    Returns:
        state: Final TrainState after training.
        losses: List of loss values per epoch.
        best_params: Parameters with lowest observed loss.
        variables: Initial model variables (could include batchnorm, etc.).
    """
    # Define explicit initial state
    initial_state  = jnp.array([[1., 1., 1., 0., 0., 0., 1., 1., 1., 0., 0., 0.]])

    # Initialize training state
    state, variables = createTrainState(
        rng, model_dict, inputs, features, initial_state, learning_rate, dropout_rate, clip_norm
    )

    # Initial losses and best params for later use
    losses = []
    best_loss = float('inf')
    best_params = None
    best_rng = None

    for epoch in range(1, num_epochs + 1):
        rng, step_rng = split(rng)
        state, loss = constrained_train_step(state, inputs, features, targets, initial_state, step_rng)

        losses.append(loss)

        # Track best parameters
        if loss < best_loss:
            best_loss = loss
            best_params = state.params
            best_rng = step_rng

        # Print progress every 10 epochs
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:4d} | Loss: {loss:.4e}")

    return state, losses, best_params, variables, initial_state, best_rng