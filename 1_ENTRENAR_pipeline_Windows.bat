@echo off
chcp 65001 >nul
cd /d "%~dp0"
title SMA Tuberculosis - PASO 1: Entrenar pipeline
echo ============================================================
echo   PASO 1 - ENTRENAR EL PIPELINE EN VIVO (6 AGENTES)
echo ============================================================
echo.
echo Instalando dependencias (solo la primera vez)...
python -m pip install -r requirements.txt
echo.
echo Ejecutando el sistema multiagente...
echo (vas a ver a cada agente trabajar en pantalla)
echo.
python sma_tuberculosis.py
echo.
echo ============================================================
echo   LISTO. Ahora ejecuta:  2_ABRIR_app_Windows.bat
echo ============================================================
pause
