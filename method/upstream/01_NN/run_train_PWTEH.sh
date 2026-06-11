#!/bin/zsh
set -e  # bricht sofort ab, wenn ein Skript fehlschlägt

# --- Virtual Environment aktivieren ---
source ~/Research/Jaxenv/bin/activate

# --- Python-Skripte ausführen ---
python3 train_PWTEH_iso_plane.py
python3 train_PWTEH_ani_plane.py
python3 train_PWTEH_iso_ani_plane.py