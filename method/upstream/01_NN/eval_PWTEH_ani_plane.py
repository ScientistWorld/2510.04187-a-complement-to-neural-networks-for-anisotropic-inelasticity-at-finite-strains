# -*- coding: utf-8 -*-
from jax import config
config.update("jax_enable_x64", True)

import os
from pathlib import Path
import pickle
import numpy as np
import jax.numpy as jnp
from jax import random
import flax.linen as nn
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Externe Trainings-Initialisierer
from TRAINscripts.Train_one_fiber_Liquid_EM import createTrainState as create_Liquid
from TRAINscripts.Train_one_fiber_expm_integrator import createTrainState as create_expm_integrator

# ==== SAVE / DATA PATHS ====
save_path = Path("./RESULTS/PWTEH/ani/plane")
data_dir  = Path("./DATA/PWTEH/ani/plane")
para_dir  = Path("./RESULTS/PWTEH/ani/plane")
norm_file = Path("./RESULTS/PWTEH/ani/plane/normalization_value.txt")

element_nr = 53

# ==== DATEI LADEN ====
file_path = data_dir / f"element_{element_nr}.txt"
if not file_path.exists():
    raise FileNotFoundError(f"Datei nicht gefunden: {file_path}")

np_data = np.loadtxt(str(file_path))

# ==== NORMALISIERUNG LADEN ====
if not norm_file.exists():
    raise FileNotFoundError(f"Normalisierungsdatei nicht gefunden: {norm_file}")

with open(norm_file, "r") as f:
    line = f.read().strip()
    # erwartet z.B. "max_stress=123.456"
    try:
        max_stress = float(line.split("=")[1])
    except Exception as e:
        raise ValueError(f"Kann max_stress aus {norm_file} nicht lesen: '{line}'") from e

# ==== PREPROCESSING (√2-Skalierung) ====
np_data[..., 4:7]   /= np.sqrt(2.0)
np_data[..., 10:13] *= np.sqrt(2.0)

# ==== IN JAX ARRAYS KONVERTIEREN ====
# inputs: (1, T, 7)  targets: (1, T, 6)
inputs  = jnp.expand_dims(jnp.asarray(np_data[:, 0:7]), axis=0)
targets = jnp.expand_dims(jnp.asarray(np_data[:, 7:13]), axis=0)

# ==== STRUCTURAL VECTOR (wird als zusätzliche 3 Features an alle Zeitschritte angehängt) ====
vec = jnp.array([1.0, 1.0, 0.0])
vec = vec / jnp.linalg.norm(vec)

# vec über Batch- und Zeitachsen broadcasten -> (B, T, 3)
B, T, _ = inputs.shape
vec_bt3 = jnp.broadcast_to(vec, (B, T, vec.shape[0]))

# An die Inputs entlang der letzten Achse anhängen: (B, T, 7+3) = (B, T, 10)
inputs = jnp.concatenate([inputs, vec_bt3], axis=-1)

# ==== MODELL-KONFIGURATION ====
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
    # Liquid-Zweige
    "hidden_source_dims":       [12, 12, 8, 8],
    "hidden_alpha_dims":        [12, 12, 8, 8],
    "activations_source":       [nn.gelu, nn.gelu, nn.gelu, nn.gelu],
    "activations_alpha":        [nn.gelu, nn.gelu, nn.gelu, nn.gelu],
}

# ==== RNG ====
rng_key = random.PRNGKey(0)

# ==== PARAMETER LADEN ====
path_params = para_dir / "checkpoint.pkl"
if not path_params.exists():
    raise FileNotFoundError(f"Checkpoint nicht gefunden: {path_params}")

with open(path_params, "rb") as f:
    loaded_params = pickle.load(f)

#---------------------------------------------
# Initialisierung: Liquid-Version
#---------------------------------------------
initial_state_liquid = jnp.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])  # (1, 6)

state_liquid, _ = create_Liquid(
    rng_key,
    model_dict,
    inputs,
    features=None,
    initial_state=initial_state_liquid,
    learning_rate=0.0,
    dropout_rate=0.0,
    clip_norm=0.0,
)

y_liquid, _ = state_liquid.apply_fn(
    {"params": loaded_params},
    inputs,
    features=None,
    initial_state=initial_state_liquid,
    training=False,
    rngs={"dropout": rng_key},
)

# Zurückskalieren
y_liquid = y_liquid * max_stress  # (B, T, 6)

#---------------------------------------------
# Initialisierung: expliziter Integrator (expm)
#---------------------------------------------
initial_state_expm = jnp.array([[1., 1., 1., 0., 0., 0., 1., 1., 1., 0., 0., 0.]])  # (1, 12)

# Parameterauswahl: nur Zweige, die im Integrator benötigt werden
filtered_model_dict = {
    k: v
    for k, v in model_dict.items()
    if k not in ("hidden_source_dims", "hidden_alpha_dims", "activations_source", "activations_alpha")
}

state_expm, _ = create_expm_integrator(
    rng_key,
    filtered_model_dict,
    inputs,
    features=None,
    initial_state=initial_state_expm,
    learning_rate=0.0,
    dropout_rate=0.0,
    clip_norm=0.0,
)

# Mapping der geladenen Parameter auf die Struktur des Integrator-Moduls
filtered_params = {
    "ScaniCANN_expm_integrator_0": {
        k: v for k, v in loaded_params["ScaniCANN_Liquid_EM_0"].items() if k in ("psi", "phi")
    }
}

y_expm = state_expm.apply_fn(
    {"params": filtered_params},
    inputs,
    features=None,
    initial_state=initial_state_expm,
    training=False,
    rngs={"dropout": rng_key},
)

y_expm = y_expm * max_stress  # (B, T, 6)

#---------------------------------------------
# Plot: Targets vs. Vorhersagen (Liquid & expm)
#---------------------------------------------
fig = plt.figure(figsize=(12, 8))
gs  = gridspec.GridSpec(3, 3, figure=fig)

# Infofeld links oben
ax_info = fig.add_subplot(gs[0, 0])
ax_info.axis('off')
ax_info.set_title('Vergleich: Targets vs. Vorhersagen', loc='left')

# 6 Komponentenplots: Spalten 2-3, Zeilen 1-3
for i in range(6):
    row = i // 2       # 0,1,2
    col = i % 2 + 1    # 1 oder 2 (Spalte 2 oder 3)
    ax = fig.add_subplot(gs[row, col])
    ax.plot(targets[0, :, i], label='Targets')
    ax.plot(y_liquid[0, :, i], label='Prediction (Liquid)')
    ax.plot(y_expm[0, :, i],   label='Prediction (expm)')
    ax.set_title(f'Komponente {i}')
    ax.set_xlabel('Zeitindex')
    ax.set_ylabel('Wert')
    ax.grid(True, linestyle=':')
    ax.legend()

# Leere Fläche unten links (optisch ausbalanciert)
ax_empty = fig.add_subplot(gs[1:, 0])
ax_empty.axis('off')

plt.tight_layout()
plt.show()

#---------------------------------------------
# SAVE
#---------------------------------------------

T = targets.shape[1]
time_idx = np.arange(T)  # 0..T-1

# Daten zusammenstellen: [Zeit | Targets(6) | Liquid(6) | Expm(6)]  -> 1 + 18 = 19 Spalten
data_out = np.column_stack([
    time_idx,
    targets[0, :, 0:6],
    y_liquid[0, :, 0:6],
    y_expm[0, :, 0:6],
]).astype(float)

# Header bauen
header_cols = (
    ["Zeitindex"] +
    [f"Targets_{i}" for i in range(6)] +
    [f"Liquid_{i}"  for i in range(6)] +
    [f"Expm_{i}"    for i in range(6)]
)
header = " ".join(header_cols)

# Zielpfad & Dateiname (z.B. elem_0111.txt)
save_path.mkdir(parents=True, exist_ok=True)
outfile = save_path / f"elem_{element_nr:04d}.txt"

# Speichern als TXT (ohne führendes '# ' im Header)
np.savetxt(
    outfile,
    data_out,
    fmt="%.8e",          # wissenschaftliche Notation mit 8 Nachkommastellen
    delimiter="\t",
    header=header,
    comments=""          # entfernt das standardmäßige '#'
)

print(f"Gespeichert: {outfile}")