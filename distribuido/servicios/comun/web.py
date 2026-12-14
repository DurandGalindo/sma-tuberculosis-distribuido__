"""Piezas comunes a los servicios FastAPI: arranque, eventos y metricas."""
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

from servicios.comun import eventos
from servicios.comun.almacen import inicializar

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")


def crear_app(titulo, modelo=None, recargar_con_eventos=False):
    @asynccontextmanager
    async def vida(app):
        inicializar()
        if modelo is not None:
            modelo.recargar()
            if recargar_con_eventos and os.environ.get("USAR_EVENTOS", "1") == "1":
                eventos.escuchar_en_segundo_plano(
                    "modelo.entrenado", lambda msg: modelo.recargar(forzar=True))
        yield

    app = FastAPI(title=f"SMA-TB · {titulo}", version="2.0", lifespan=vida)
    try:  # metricas Prometheus en /metrics
        from prometheus_fastapi_instrumentator import Instrumentator
        Instrumentator().instrument(app).expose(app, include_in_schema=False)
    except ImportError:
        pass
    return app
