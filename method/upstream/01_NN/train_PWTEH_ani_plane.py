from jax import config
config.update("jax_enable_x64", True)
from TRAINscripts.Train_one_fiber_Liquid_EM import train_model
from TRAINscripts.Train_one_fiber_expm_integrator import createTrainState as create_expm_integrator
import numpy as np
import jax.numpy as jnp
from jax.random import key
import flax.linen as nn
from flax.serialization import to_bytes
import pickle
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
import os
from glob import glob

# ==== SAVE PATH ====
save_path = Path("./RESULTS/PWTEH/ani/plane")

# ==== KONFIGURATION ====
data_dir = "./DATA/PWTEH/ani/plane"
max_files_to_load = 2130         # z. B. nur 5 Dateien laden
random_selection = False      # True: zufällig auswählen
specific_ids = None           # z. B. [123, 456] – nur diese Elemente laden (überschreibt alles andere)
time_steps = 120              # Anzahl der Zeitschritte

# ==== DATEIEN LADEN ====
all_files = sorted(glob(os.path.join(data_dir, "element_1*.txt")))

# Optional: nur bestimmte IDs
if specific_ids is not None:
    file_list = [os.path.join(data_dir, f"element_{i}.txt") for i in specific_ids]
elif random_selection:
    file_list = list(np.random.choice(all_files, size=max_files_to_load, replace=False))
else:
    file_list = all_files[:max_files_to_load]  # die ersten N Dateien

print(f"Loading {len(file_list)} data sets...")

# ==== DATEN VERARBEITUNG ====
inputs_list = []
targets_list = []

# Structural vector
vec = jnp.array([1., 1., 0.])
vec /= jnp.sqrt( vec.T @ vec )

for file_path in file_list:
    np_data = np.loadtxt(file_path)

    # Preprocessing (√2-Skalierung)
    np_data[..., 4:7] /= np.sqrt(2.)
    np_data[..., 10:13] *= np.sqrt(2.)

    # Nur erste Zeitschritte nehmen
    np_data = np_data[:time_steps, :]

    input_part = np_data[:, 0:7]     # dt + features
    target_part = np_data[:, 7:13]   # Zielgrößen

    # Wiederhole den Vektor für jede der Zeilen
    repeated_vecs = jnp.tile(vec, (input_part.shape[0], 1))

    # An die Inputs anhängen (axis=1, da Spalten)
    input_part = jnp.hstack([input_part, repeated_vecs])

    inputs_list.append(input_part)
    targets_list.append(target_part)

# ==== IN JAX ARRAYS KONVERTIEREN ====
inputs = jnp.array(inputs_list)
targets = jnp.array(targets_list)

max_targets = jnp.max(jnp.abs(targets))
targets /= max_targets

# dictionary
model_dict = {
    # energy psi
    "hidden_dims_convex":       [16, 16, 16, 16],
    "activations_convex":       [jnp.exp, nn.softplus, nn.softplus, nn.softplus],
    "output_activation":        nn.softplus,
    "hidden_dims_non_convex":   [],
    "activations_non_convex":   [],
    # potential phi
    "hidden_f_dims":            [16, 16, 16],
    "activations_f":            [nn.tanh, nn.tanh, nn.softplus],
    "hidden_u_dims":            [],
    "activations_u":            [],
    "output_dim_ICNN":          4,
    "hidden_y_dims":            [16, 16, 16],
    "activations_y":            [jnp.exp, nn.relu, nn.relu],
    "hidden_x_dims":            [],
    "activations_x":            [],
    # Liquid
    "hidden_source_dims":       [12, 12, 8, 8],
    "hidden_alpha_dims":        [12, 12, 8, 8],
    "activations_source":       [nn.gelu, nn.gelu, nn.gelu, nn.gelu],
    "activations_alpha":        [nn.gelu, nn.gelu, nn.gelu, nn.gelu],
}

# --- load parameters
initial_parameters = None

# --- Perform Training
rng_key = key(0)
state, losses, best_params, variables, initial_state, best_rng = train_model(rng = rng_key,
                model_dict = model_dict,
                inputs = jnp.expand_dims(inputs[0,:40,:], axis=0),
                targets = jnp.expand_dims(targets[0,:40,:], axis=0),
                features = None,
                learning_rate = 1e-3,
                dropout_rate = .0,
                clip_norm = 1e-3,
                num_epochs = 500,
                initial_parameters = initial_parameters)

state, losses, best_params, variables, initial_state, best_rng = train_model(rng = rng_key,
                model_dict = model_dict,
                inputs = inputs,
                targets = targets,
                features = None,
                learning_rate = 1e-3,
                dropout_rate = .0,
                clip_norm = 1e-3,
                num_epochs = 10000,
                initial_parameters = best_params)

# --- Save Parameters
# Pfade
save_path_to_byte       = save_path / "checkpoint.msgpack"
save_path_pickle        = save_path / "checkpoint.pkl"
save_path_losses        = save_path / "losses.txt"
save_path_max_target    = save_path / "normalization_value.txt"

# create folder
save_path.mkdir(parents=True, exist_ok=True)

# Speichern als Byte-Stream
bytes_output = to_bytes(best_params)
with open(save_path_to_byte, "wb") as f:
    f.write(bytes_output)

# Speichern als Pickle (Python-Objekt)
with open(save_path_pickle, "wb") as f:
    pickle.dump(best_params, f)

# Speichern der Losses als Text
with open(save_path_losses, "w") as f:
    f.write("epoch\tloss\tloss1\tloss2\n")
    for i, l in enumerate(losses, 1):
        f.write(f"{i}\t{l['loss']:.6e}\t{l['loss1']:.6e}\t{l['loss2']:.6e}\n")

# save max targets
with open(save_path_max_target, "w") as f:
    f.write(f"max_targets = {max_targets:.6e}\n")


# --- Evaluate Training Data
y1, _ = state.apply_fn({"params": best_params}, inputs, features = None, initial_state = initial_state, training=False, rngs={"dropout": rng_key})

#---------------------------------------------
# initialize explicit integrator version
#---------------------------------------------
initial_state  = jnp.array([[1., 1., 1., 0., 0., 0., 1., 1., 1., 0., 0., 0.]])

filtered_model_dict = {
    k: v for k, v in model_dict.items() if k not in ("hidden_source_dims", "hidden_alpha_dims", "activations_source", "activations_alpha")
}

# Initialize training state
state_expm, _ = create_expm_integrator(
    rng_key, filtered_model_dict, inputs, features = None, initial_state=initial_state, learning_rate=0., dropout_rate=0., clip_norm=0.
)

filtered_params = {
    "ScaniCANN_expm_integrator_0": {
        k: v for k, v in best_params["ScaniCANN_Liquid_EM_0"].items() if k in ("psi", "phi")
    }
}

y1_expm = state_expm.apply_fn({"params": filtered_params}, inputs, features = None, initial_state = initial_state, training=False, rngs={"dropout": rng_key})

#---------------------------------------------
# Plot results
#---------------------------------------------
fig = plt.figure(figsize=(12, 8))

# GridSpec mit 3 Zeilen und 3 Spalten
gs = gridspec.GridSpec(3, 3)

# -------------------------
# Loss-Plot: zweite Zeile, erste Spalte (1 Zelle)
ax_loss = fig.add_subplot(gs[1, 0])

# Listen aus Dicts extrahieren
loss_vals  = [l["loss"]  for l in losses]
loss1_vals = [l["loss1"] for l in losses]
loss2_vals = [l["loss2"] for l in losses]

# Plotten
ax_loss.semilogy(loss_vals,  color='red',   label='Loss')
ax_loss.semilogy(loss1_vals, color='blue',  label='Loss1')
ax_loss.semilogy(loss2_vals, color='green', label='Loss2')

ax_loss.set_title('Losses over iterations')
ax_loss.set_xlabel('Iteration')
ax_loss.set_ylabel('Loss value')
ax_loss.grid(True)
ax_loss.legend()

# -------------------------
# Komponentenplots: restliches 3x2 Raster
# Diese belegen:  
# Spalte 2 und 3, Zeilen 1 bis 3 (also gs[0:3, 1:3])  
# Da gs-Objekt keine direkte Zuweisung für mehrere Plots an Teilbereich erlaubt,
# erzeugen wir die 6 Subplots einzeln und platzieren sie passend.

for i in range(6):
    row = i // 2      # 0,1,2
    col = i % 2 + 1   # 1 oder 2 (Spalte 2 oder 3)
    ax = fig.add_subplot(gs[row, col])
    ax.plot(targets[0, :, i], label='Targets')
    ax.plot(y1[0, :, i], label='Prediction y1')
    ax.plot(y1_expm[0, :, i], label='Prediction y1')
    ax.set_title(f'Targets vs. y1 (comp. {i})')
    ax.set_xlabel('Sample index')
    ax.set_ylabel('Value')
    ax.grid(True)
    ax.legend()

# -------------------------
# Optional: noch leere Fläche links unten (erste Spalte, zweite & dritte Zeile)
# Damit wird die Fläche nicht "leer" und Layout ist klarer.
ax_empty = fig.add_subplot(gs[1:, 0])
ax_empty.axis('off')  # leerer Platz

plt.tight_layout()
#plt.show()
save_path_plot = save_path / "plot.png"
plt.savefig(save_path_plot, dpi=300)
plt.close()