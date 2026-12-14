# Una sola imagen para todos los servicios Python; cada servicio cambia el comando.
FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/distribuido \
    SEMILLA_DIR=/app/salidas_sma CACHE_DIR=/tmp/sma-cache PROYECTO_DIR=/app
COPY distribuido/requirements-servicios.txt /tmp/req.txt
RUN pip install --no-cache-dir -r /tmp/req.txt
# Código original del proyecto (pipeline, app, datos y modelo semilla)
COPY sma_tuberculosis.py dashboard_builder.py app_streamlit_tbc.py /app/
COPY Global_Tuberculosis_Report_Case_notifications_-_WHO__2019_.csv /app/
COPY salidas_sma /app/salidas_sma
COPY .streamlit /app/.streamlit
# Capa distribuida
COPY distribuido /app/distribuido
RUN useradd --create-home sma && mkdir -p /datos /tmp/sma-cache && chown -R sma /datos /tmp/sma-cache
USER sma
EXPOSE 8000 8501
