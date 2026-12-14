@echo off
chcp 65001 >nul
cd /d "%~dp0"
title SMA Tuberculosis - PASO 2: Abrir la app
echo ============================================================
echo   PASO 2 - ABRIR EL DASHBOARD INTERACTIVO
echo   (para cerrar: vuelve aqui y presiona Ctrl + C)
echo ============================================================
echo.
python -m streamlit run app_streamlit_tbc.py
pause
