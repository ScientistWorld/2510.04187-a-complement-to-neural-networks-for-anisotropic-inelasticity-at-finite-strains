#!/bin/zsh
set -e  # bricht sofort ab, wenn ein Skript fehlschlägt

# --- Virtual Environment aktivieren ---
source ~/Research/Jaxenv/bin/activate

# --- Python-Skripte ausführen ---
python3 main_CookWH_NNiso_R1.py         # isotropic
python3 main_CookWH_NNiso_R2.py
python3 main_CookWH_NNani_R1.py         # anisotropic
python3 main_CookWH_NNani_R2.py