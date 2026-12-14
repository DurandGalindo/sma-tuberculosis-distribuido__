#!/usr/bin/env bash
cd "$(dirname "$0")" || exit 1
echo "== PASO 2: Abrir la app (Ctrl+C para cerrar) =="
python3 -m streamlit run app_streamlit_tbc.py
