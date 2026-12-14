#!/usr/bin/env bash
cd "$(dirname "$0")" || exit 1
echo "== PASO 1: Entrenar pipeline en vivo =="
python3 -m pip install -r requirements.txt
python3 sma_tuberculosis.py
echo "Listo. Ahora ejecuta: bash 2_abrir_app_Mac_Linux.sh"
