#!/bin/zsh
set -e  # bricht sofort ab, wenn ein Skript fehlschlägt

export MPLBACKEND=Agg

# --- Virtual Environment aktivieren ---
source ~/Research/Jaxenv/bin/activate

# --- Python-Skripte ausführen ---
python3 main_LiNN_iso.py
python3 main_LiNN_ani.py
python3 main_RNN_iso.py
python3 main_RNN_ani.py