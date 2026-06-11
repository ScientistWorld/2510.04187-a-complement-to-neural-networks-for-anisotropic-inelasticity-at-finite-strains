"""
Training script for an RNN model with iCANN explicit Liquid NN with exponential time difference.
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
from flax.serialization import from_bytes

from ConstiNNscripts.RNN_iCANN_Liquid_EM import RNN_iCANN_Liquid_EM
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
    model = RNN_iCANN_Liquid_EM(iCANN_dict=model_dict,dropout_rate=dropout_rate)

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
                 eps: float = 1e-8,
                 idx: jnp.ndarray | None = None ) -> jnp.ndarray:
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
        idx: index of targets to be trained on

    Returns:
        Scalar loss value.
    """
    # Apply model in training mode
    y_pred, y_evo = apply_fn(
        {"params": params},
        inputs,
        features=features,
        initial_state=initial_state,
        training=True,
        rngs={"dropout": rng}
    )

    # default value
    if idx is None:
        idx = jnp.arange(targets.shape[-1])

    # loss stress
    loss1 = jnp.mean( (y_pred[:,:,idx] - targets[:,:,idx])**2 ) #/ ( jnp.max(jnp.abs(targets))**2 + eps )

    # loss evolution equation
    loss2 = 1000. * jnp.mean( (y_evo)**2 )

    # Compute mean squared error (and normalize by variance in targets)
    loss = loss1 + loss2

    return loss, (loss1, loss2)


# -----------------------------------------------------------------------------
# Single training step (JIT compiled)
# -----------------------------------------------------------------------------
@jit
def train_step(state: train_state.TrainState,
               inputs: jnp.ndarray,
               features: jnp.ndarray,
               targets: jnp.ndarray,
               initial_state: jnp.ndarray,
               rng: PRNGKey,
               idx: jnp.ndarray | None = None):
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
    (loss, (loss1, loss2)), grads = value_and_grad(compute_loss, argnums=0, has_aux=True)(
        state.params, state.apply_fn, inputs, features, targets, initial_state, rng, idx=idx
    )

    # Apply gradients to update parameters
    state = state.apply_gradients(grads=grads)

    return state, loss, loss1, loss2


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
    state, loss, loss1, loss2 = train_step(state, *args, **kwargs)

    # Apply custom constraints to parameters (e.g., force selected kernels to be ≥ 0)
    state = state.replace(params=apply_positive_constraints(state.params))

    return state, loss, loss1, loss2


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
                num_epochs: int = 1000,
                initial_parameters = None,
                idx: jnp.ndarray | None = None):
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
        initial_parameters: Path to initial parameters or initial parameters for training.

    Returns:
        state: Final TrainState after training.
        losses: List of loss values per epoch.
        best_params: Parameters with lowest observed loss.
        variables: Initial model variables (could include batchnorm, etc.).
    """
    # Define explicit initial state
    initial_state  = jnp.array([[0., 0., 0., 0., 0., 0.]])

    # Initialize training state
    state, variables = createTrainState(
        rng, model_dict, inputs, features, initial_state, learning_rate, dropout_rate, clip_norm
    )

    # replace parameters by initial if not None
    if initial_parameters is not None:
        if isinstance(initial_parameters, str):
            with open(initial_parameters, "rb") as f:
                loaded_params = from_bytes(state.params, f.read())
            state = state.replace(params=loaded_params)
        else:
            state = state.replace(params=initial_parameters)

    # Initial losses and best params for later use
    losses = []
    best_loss = float('inf')
    best_params = state.params
    best_rng = None

    for epoch in range(1, num_epochs + 1):
        # perform train step
        rng, step_rng = split(rng)
        state, loss, loss1, loss2 = constrained_train_step(state, inputs, features, targets, initial_state, step_rng, idx)

        losses.append({"loss": loss, "loss1": loss1, "loss2": loss2})

        # Track best parameters
        if loss < best_loss:
            best_loss = loss
            best_params = state.params
            best_rng = step_rng

        # Print progress every 10 epochs
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:4d} | Loss: {loss:.4e} | Loss1: {loss1:.4e} | Loss2: {loss2:.4e}")

    return state, losses, best_params, variables, initial_state, best_rng