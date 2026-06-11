import jax
import jax.numpy as jnp
import numpy as np
from flax.training import train_state
import flax.linen as nn
import optax
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from LiNN import LiquidNN
import os
from glob import glob

# NEW: Serialization-Import (minimal-invasiv)
import flax.serialization as serialization

# ======================================================================
# Custom TrainState (params, optimizer state, apply_fn)
# ======================================================================
class TrainState(train_state.TrainState):
    pass

# ======================================================================
# Helper: TrainState erzeugen
# ======================================================================
def create_train_state(rng, model, learning_rate, input_shape):
    """
    Initializes the model parameters and optimizer.

    Args:
        rng: JAX random key for parameter initialization
        model: Flax Module (your RNN model)
        learning_rate: learning rate for optimizer
        input_shape: shape of dummy input to initialize parameters

    Returns:
        TrainState object holding params and optimizer state
    """
    params = model.init(rng, jnp.ones(input_shape))
    tx = optax.adam(learning_rate)
    return TrainState.create(apply_fn=model.apply, params=params, tx=tx)

# ======================================================================
# Loss
# ======================================================================
def mse_loss(pred, target):
    return jnp.mean((pred - target) ** 2)

# ======================================================================
# Single training step (JIT)
# ======================================================================
@jax.jit
def train_step(state, batch_inputs, batch_targets):
    def loss_fn(params):
        preds = state.apply_fn(params, batch_inputs)
        loss = mse_loss(preds, batch_targets)
        return loss
    grad_fn = jax.value_and_grad(loss_fn)
    loss, grads = grad_fn(state.params)
    state = state.apply_gradients(grads=grads)
    return state, loss

# ======================================================================
# Main
# ======================================================================
if __name__ == '__main__':

    # ------------------ Konfiguration ------------------
    output_dim  = 6
    state_dim   = 6
    epochs      = 5000

    # ------------------ Serialization/Testing Konfiguration (NEW, minimal) ------------------
    save_params_path = "checkpoints/LiNN_iso_liquidnn.params"        # z.B. "checkpoints/liquidnn.params"
    save_scaler_path = "checkpoints/LiNN_iso_max_targets.npy"        # z.B. "checkpoints/max_targets.npy"
    load_params_path = "checkpoints/LiNN_iso_liquidnn.params"        # z.B. "checkpoints/liquidnn.params"
    load_scaler_path = "checkpoints/LiNN_iso_max_targets.npy"        # z.B. "checkpoints/max_targets.npy"
    results_dir      = "checkpoints/results/LiNN_iso/"
    test_ids         = [111,53]      # z.B. [2112, 2113, 2200]
    skip_training    = True       # True => Training überspringen (nur Laden & Testen)

    # ------------------ Daten laden (Training) ------------------
    data_dir = "./PWTEH/iso/plane"
    max_files_to_load = 2130
    random_selection = False
    specific_ids = None
    time_steps = 120

    all_files = sorted(glob(os.path.join(data_dir, "element_1*.txt")))

    if specific_ids is not None:
        file_list = [os.path.join(data_dir, f"element_{i}.txt") for i in specific_ids]
    elif random_selection:
        file_list = list(np.random.choice(all_files, size=max_files_to_load, replace=False))
    else:
        file_list = all_files[:max_files_to_load]

    print(f"Loading {len(file_list)} data sets...")

    inputs_list = []
    targets_list = []

    for file_path in file_list:
        np_data = np.loadtxt(file_path)

        # √2-Skalierung (Engineering Shear vs. Tensor-Komponenten)
        np_data[..., 4:7]  /= np.sqrt(2.)
        np_data[..., 10:13] *= np.sqrt(2.)

        # Nur die ersten time_steps
        np_data = np_data[:time_steps, :]

        input_part  = np_data[:, 0:7]   # dt + features
        target_part = np_data[:, 7:13]  # Ziele

        inputs_list.append(input_part)
        targets_list.append(target_part)

    # In JAX-Arrays konvertieren
    inputs  = jnp.array(inputs_list)
    targets = jnp.array(targets_list)

    # Globale Skalierung der Targets (Training)
    max_targets = jnp.max(jnp.abs(targets))
    targets     /= max_targets

    x_train = inputs
    y_train = targets

    # ------------------ Daten laden (Test) ------------------
    np_data = np.loadtxt(os.path.join(data_dir, "element_2112.txt"))
    np_data[..., 4:7]   /= np.sqrt(2.)
    np_data[..., 10:13] *= np.sqrt(2.)

    x_test = jnp.expand_dims(np_data[:, 0:7], axis=0)   # (1, T, 7)
    y_test = jnp.expand_dims(np_data[:, 7:13], axis=0)  # (1, T, 6)  (unskaliert!)

    # ------------------ Modell definieren ------------------
    model = LiquidNN(
                    hidden_source_dims=[64, 64, 64, 64], 
                    hidden_alpha_dims=[64, 64, 64, 64], 
                    state_dim=state_dim, 
                    output_dim=output_dim, 
                    dt=x_train[0,0,0], 
                    activations_source=[nn.gelu, nn.gelu, nn.gelu, nn.gelu],
                    activations_alpha=[nn.gelu, nn.gelu, nn.gelu, nn.gelu],
    )

    # ------------------ Training State ------------------
    rng = jax.random.PRNGKey(42)
    state = create_train_state(rng, model, learning_rate=1e-3, input_shape=x_train.shape)

    # ------------------ Parameter/Scaler laden (NEW) ------------------
    if load_params_path is not None and os.path.isfile(load_params_path):
        with open(load_params_path, "rb") as f:
            state = state.replace(params=serialization.from_bytes(state.params, f.read()))
        print(f"Geladene Parameter: {load_params_path}")

    if load_scaler_path is not None and os.path.isfile(load_scaler_path):
        max_targets = jnp.array(np.load(load_scaler_path))
        print(f"Geladener Skalierungsfaktor: {load_scaler_path}")

    # ------------------ Training Loop ------------------
    losses      = []
    best_loss   = float('inf')
    best_params = None

    if not skip_training:
        for epoch in range(1, epochs + 1):
            state, loss = train_step(state, x_train, y_train)
            losses.append(loss)

            if float(loss) < best_loss:
                best_loss   = float(loss)
                best_params = state.params

            if epoch == 1 or epoch % 10 == 0:
                print(f"Epoch {epoch:4d} | Loss: {float(loss):.4e}")

        # Beste Parameter setzen
        state = state.replace(params=best_params)

        # ------------------ Parameter/Scaler speichern (NEW) ------------------
        if save_params_path is not None:
            os.makedirs(os.path.dirname(save_params_path), exist_ok=True)
            with open(save_params_path, "wb") as f:
                f.write(serialization.to_bytes(state.params))
            print(f"Parameter gespeichert: {save_params_path}")

            loss_values = np.array([float(l) for l in losses])  # JAX-Values -> float
            losses_path = os.path.splitext(save_params_path)[0] + "_losses.txt"
            np.savetxt(losses_path, loss_values, fmt="%.8e")
            print(f"Losses gespeichert: {losses_path}")

        if save_scaler_path is not None:
            os.makedirs(os.path.dirname(save_scaler_path), exist_ok=True)
            np.save(save_scaler_path, np.array(max_targets))
            print(f"max_targets gespeichert: {save_scaler_path}")

    # ------------------ Evaluation ------------------
    if not skip_training:
        y_train_eval = state.apply_fn(state.params, x_train)            # skaliert (wie y_train)

    # Für den Test: Vorhersage wird zurückskaliert zu physikalischen Einheiten
    # (y_test ist unskaliert, y_test_eval wird mit max_targets rückskaliert)

    # ======================================================================
    # Plotten: Zwei separate Figures, ein gemeinsames plt.show()
    # ======================================================================

    # ------------------ Figure 1: Training (Loss + Targets vs. y_train_eval) ------------------
    if not skip_training:
        fig1 = plt.figure(figsize=(12, 8))
        gs1  = gridspec.GridSpec(3, 3, figure=fig1)

        # Loss-Plot oben links
        ax_loss = fig1.add_subplot(gs1[0, 0])
        ax_loss.semilogy(losses, label='Loss')
        ax_loss.set_title('Loss over iterations')
        ax_loss.set_xlabel('Iteration')
        ax_loss.set_ylabel('Loss value')
        ax_loss.grid(True, which='both', linestyle=':')
        ax_loss.legend()

        # Leere Fläche unten links (klarere Optik)
        ax_empty = fig1.add_subplot(gs1[1:, 0])
        ax_empty.axis('off')

        # 6 Komponentenplots: Spalten 2-3, Zeilen 1-3
        for i in range(6):
            row = i // 2        # 0,1,2
            col = i % 2 + 1     # 1 oder 2
            ax = fig1.add_subplot(gs1[row, col])
            ax.plot(y_train[0, :, i],      label='Targets (scaled)')
            ax.plot(y_train_eval[0, :, i], label='Training (scaled)')
            ax.set_title(f'Targets vs. Training (comp. {i})')
            ax.set_xlabel('Time step')
            ax.set_ylabel('Value')
            ax.grid(True, linestyle=':')
            ax.legend()

        plt.tight_layout()
        save_path_plot = os.path.splitext(save_params_path)[0] + "_plot.png"
        plt.savefig(save_path_plot, dpi=300)
        plt.close()

    # ------------------ Figure 2: Test (y_test vs. y_test_eval, beliebige IDs) ------------------
    for eid in test_ids:
        test_file = os.path.join(data_dir, f"element_{eid}.txt")
        if not os.path.isfile(test_file):
            print(f"[WARN] Testdatei nicht gefunden: {test_file}")
            continue

        np_data = np.loadtxt(test_file)
        np_data[..., 4:7]   /= np.sqrt(2.)
        np_data[..., 10:13] *= np.sqrt(2.)

        x_t = jnp.expand_dims(np_data[:time_steps, 0:7], axis=0)   # (1, T, 7)
        y_t = jnp.expand_dims(np_data[:time_steps, 7:13], axis=0)  # (1, T, 6) (unskaliert)

        if 'max_targets' not in locals():
            raise ValueError("max_targets unbekannt. Bitte trainieren oder load_scaler_path setzen.")

        y_test_eval  = max_targets * state.apply_fn(state.params, x_t)  # zurückskaliert zu physikalischen Einheiten

        # ================== NEU: TSV-Speicherfunktion bei skip_training ==================
        if skip_training:
            # Ordner anlegen
            os.makedirs(results_dir, exist_ok=True)

            # Zu NumPy konvertieren
            ts = np.arange(time_steps).reshape(-1, 1)  # (T,1)
            y_t_np = np.array(y_t[0])                  # (T,6)
            y_eval_np = np.array(y_test_eval[0])       # (T,6)

            # Zusammenführen: [TimeStep | y_t(6) | y_test_eval(6)]
            out = np.hstack([ts, y_t_np, y_eval_np])   # (T, 1+6+6 = 13)

            # Header bauen
            y_t_cols = [f"y_t_{i}" for i in range(6)]
            y_eval_cols = [f"y_test_eval_{i}" for i in range(6)]
            header = "\t".join(["TimeStep"] + y_t_cols + y_eval_cols)

            # Dateiname pro Test-ID
            out_path = os.path.join(results_dir, f"element_{eid}_y_t_vs_eval.txt")

            # Speichern (Tabulator-Delimiter, Header, wissenschaftl. Format)
            np.savetxt(out_path, out, delimiter="\t", header=header, comments="", fmt="%.8e")

            print(f"[INFO] TSV gespeichert: {out_path}")
        # ================================================================================

        fig2 = plt.figure(figsize=(12, 8))
        gs2  = gridspec.GridSpec(3, 3, figure=fig2)

        ax_info = fig2.add_subplot(gs2[0, 0])
        ax_info.axis('off')
        ax_info.set_title(f'Test: y_test vs. y_test_eval | element_{eid}', loc='left')

        for i in range(6):
            row = i // 2        # 0,1,2
            col = i % 2 + 1     # 1 oder 2
            ax = fig2.add_subplot(gs2[row, col])
            ax.plot(y_t[0, :, i],      label='y_test (unscaled)')
            ax.plot(y_test_eval[0, :, i], label='y_test_eval (unscaled)')
            ax.set_title(f'y_test vs. y_test_eval (comp. {i})')
            ax.set_xlabel('Time step')
            ax.set_ylabel('Value')
            ax.grid(True, linestyle=':')
            ax.legend()

        plt.tight_layout()

    plt.show()