import jax.numpy as jnp
import jax
from jax.random import key

class NNani:
    def __init__(self, model, params, nvec=None, max_stress=1.):
        """
        Initialize the material routine.

        Args:
            model: A JAX/Flax model representing the constitutive law.
            params: Parameters of the model.
            nvec: Optional fixed vector (e.g., loading or orientation vector).
                  Defaults to [1, 0, 0] if None.
        """
        self.model = model
        self.params = params
        self.rng_key = key(0)  # Random key for stochastic elements like dropout
        self.nvec = nvec       # Optional fixed vector for input concatenation
        self.max_stress = max_stress

    def PK2vec_and_dSdE(self, RCGnye, hist0, dt, features=None):
        """
        Evaluate the 2nd Piola-Kirchhoff stress vector and the derivative dS/dE
        for a given right Cauchy-Green deformation tensor vector and history variables.

        Args:
            RCGnye: Vector representation of the right Cauchy-Green deformation tensor (9 components).
            hist0: History variables at previous time step (1D array).
            dt: Time increment (scalar).
            features: Optional additional features for the model.

        Returns:
            PK2nye: Predicted 2nd Piola-Kirchhoff stress vector (9 components).
            dSdEnye: Jacobian matrix of the stress with respect to RCGnye (9x9 matrix).
            hist: Updated history variables after model evaluation.
        """

        # Indices for shear components in vectorized tensor notation (Voigt-like)
        shear_idx = slice(3, 6)
        scale = 1. / jnp.sqrt(2)  # Scaling factor for shear components (common in tensor vectorization)

        # Use user-provided nvec or default to unit vector along x-axis
        if self.nvec is None:
            nvec = jnp.array([1., 0., 0.])
        else:
            nvec = self.nvec
        nvec /= jnp.sqrt( nvec.T @ nvec )

        # Scale the shear components of the RCGnye input accordingly
        RCGvec = RCGnye.at[shear_idx].multiply(scale)

        # Prepare inputs for the model: concatenate dt, scaled RCG vector, and nvec
        # Add batch dimension (1) as model expects batched inputs
        inputs = jnp.concatenate([jnp.array([dt]), RCGvec, nvec])[None, :]

        # Add batch dimension to history variables for model compatibility
        hist0 = hist0[None, :]

        # Indices of history variables to perturb temporarily
        idxs = jnp.array([0, 1, 2, 6, 7, 8])

        # Temporarily increment selected history entries by 1 before model call
        hist0_modified = hist0.at[:, idxs].add(1.0)

        # Call the model: it returns updated history and predicted stress vector
        hist, PK2vec = self.model.apply(
            {"params": self.params},
            hist0_modified, inputs, features,
            rngs={"dropout": self.rng_key}
        )

        # After model call, revert the temporary increment of history variables
        hist = hist.at[:, idxs].add(-1.0)

        # Remove batch dimension from results
        hist = hist[0]
        PK2vec = self.max_stress * PK2vec[0]

        # Rescale shear components of predicted PK2 stress vector back
        PK2nye = PK2vec.at[shear_idx].multiply(scale)

        # Define a wrapped model function for Jacobian computation
        def model_wrapped(RCGnye_):
            """
            Compute the PK2 stress vector for a given RCGnye input.
            This function is vectorized for differentiation.
            """
            # Apply shear scaling to input strain vector
            RCGvec_ = RCGnye_.at[shear_idx].multiply(scale)

            # Concatenate inputs and add batch dimension
            inputs_ = jnp.concatenate([jnp.array([dt]), RCGvec_, nvec])[None, :]

            # Evaluate model output stress vector
            _, PK2vec_ = self.model.apply(
                {"params": self.params},
                hist0_modified, inputs_, features,
                rngs={"dropout": self.rng_key}
            )

            # Remove batch dimension and rescale shear components
            PK2vec_ = PK2vec_[0]
            return PK2vec_.at[shear_idx].multiply(scale)

        # Calculate Jacobian dS/dE using forward-mode autodiff on the wrapped model
        dSdEnye = self.max_stress * 2. * jax.jacfwd(model_wrapped)(RCGnye)

        return PK2nye, dSdEnye, hist

class NNiso:
    def __init__(self, model, params, max_stress=1.):
        """
        Initialize the material routine.

        Args:
            model: A JAX/Flax model representing the constitutive law.
            params: Parameters of the model.
            nvec: Optional fixed vector (e.g., loading or orientation vector).
                  Defaults to [1, 0, 0] if None.
        """
        self.model = model
        self.params = params
        self.rng_key = key(0)  # Random key for stochastic elements like dropout
        self.max_stress = max_stress

    def PK2vec_and_dSdE(self, RCGnye, hist0, dt, features=None):
        """
        Evaluate the 2nd Piola-Kirchhoff stress vector and the derivative dS/dE
        for a given right Cauchy-Green deformation tensor vector and history variables.

        Args:
            RCGnye: Vector representation of the right Cauchy-Green deformation tensor (9 components).
            hist0: History variables at previous time step (1D array).
            dt: Time increment (scalar).
            features: Optional additional features for the model.

        Returns:
            PK2nye: Predicted 2nd Piola-Kirchhoff stress vector (9 components).
            dSdEnye: Jacobian matrix of the stress with respect to RCGnye (9x9 matrix).
            hist: Updated history variables after model evaluation.
        """

        # Indices for shear components in vectorized tensor notation (Voigt-like)
        shear_idx = slice(3, 6)
        scale = 1. / jnp.sqrt(2)  # Scaling factor for shear components (common in tensor vectorization)

        # Scale the shear components of the RCGnye input accordingly
        RCGvec = RCGnye.at[shear_idx].multiply(scale)

        # Prepare inputs for the model: concatenate dt, scaled RCG vector, and nvec
        # Add batch dimension (1) as model expects batched inputs
        inputs = jnp.concatenate([jnp.array([dt]), RCGvec])[None, :]

        # Add batch dimension to history variables for model compatibility
        hist0 = hist0[None, :]

        # Indices of history variables to perturb temporarily
        idxs = jnp.array([0, 1, 2, 6, 7, 8])

        # Temporarily increment selected history entries by 1 before model call
        hist0_modified = hist0.at[:, idxs].add(1.0)

        # Call the model: it returns updated history and predicted stress vector
        hist, PK2vec = self.model.apply(
            {"params": self.params},
            hist0_modified, inputs, features,
            rngs={"dropout": self.rng_key}
        )

        #jax.debug.print("hist0={b}, hist={a}, RCGvec={c}",b=hist0_modified, a=hist, c=RCGvec)

        # After model call, revert the temporary increment of history variables
        hist = hist.at[:, idxs].add(-1.0)

        # Remove batch dimension from results
        hist = hist[0]
        PK2vec = self.max_stress * PK2vec[0]

        # Rescale shear components of predicted PK2 stress vector back
        PK2nye = PK2vec.at[shear_idx].multiply(scale)

        # Define a wrapped model function for Jacobian computation
        def model_wrapped(RCGnye_):
            """
            Compute the PK2 stress vector for a given RCGnye input.
            This function is vectorized for differentiation.
            """
            # Apply shear scaling to input strain vector
            RCGvec_ = RCGnye_.at[shear_idx].multiply(scale)

            # Concatenate inputs and add batch dimension
            inputs_ = jnp.concatenate([jnp.array([dt]), RCGvec_])[None, :]

            # Evaluate model output stress vector
            _, PK2vec_ = self.model.apply(
                {"params": self.params},
                hist0_modified, inputs_, features,
                rngs={"dropout": self.rng_key}
            )

            # Remove batch dimension and rescale shear components
            PK2vec_ = PK2vec_[0]
            return PK2vec_.at[shear_idx].multiply(scale)

        # Calculate Jacobian dS/dE using forward-mode autodiff on the wrapped model
        dSdEnye = self.max_stress * 2. * jax.jacfwd(model_wrapped)(RCGnye)

        return PK2nye, dSdEnye, hist