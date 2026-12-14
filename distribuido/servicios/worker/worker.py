"""Worker de entrenamiento (Agente 3a + selección de modelo).

Escucha 'datos.nuevos', corre el pipeline original de 6 agentes sobre el CSV
recibido, sube el resultado al almacén como versión nueva, registra sus métricas
y publica 'modelo.entrenado'.
"""
import logging
import os
import shutil
import sys
import tempfile

import pandas as pd

sys.path.insert(0, os.environ.get("PROYECTO_DIR", "/app"))
from sma_tuberculosis import SistemaMultiagenteTB  # noqa: E402  (código original, sin cambios)

from servicios.comun import bd, eventos  # noqa: E402
from servicios.comun.almacen import (SEMILLA_DIR, almacen, inicializar,  # noqa: E402
                                     ruta_local, siguiente_version)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("worker")


def registrar_modelo(version, carpeta):
    m = pd.read_csv(os.path.join(carpeta, "metricas_tbc_regresion.csv")).sort_values("RMSE").iloc[0]
    with bd.sesion() as s:
        if s.get(bd.Modelo, version) is None:
            s.add(bd.Modelo(version=version, nombre=m["Modelo"], r2=float(m["R2"]),
                            rmse=float(m["RMSE"]), mae=float(m["MAE"])))
            s.commit()
    return m


def entrenar(msg):
    id_ = msg.get("dataset_id")
    if id_:
        bd.actualizar_dataset(id_, estado="entrenando")
    tmp = tempfile.mkdtemp(prefix="sma-entreno-")
    try:
        log.info("Reentrenando con %s", msg["ruta_csv"])
        ctx = SistemaMultiagenteTB(msg["ruta_csv"], tmp).correr()
        version = siguiente_version()
        almacen().subir(tmp, version)      # la versión queda completa antes de activarla
        almacen().fijar_actual(version)
        m = registrar_modelo(version, tmp)
        if id_:
            bd.actualizar_dataset(id_, estado="listo", version_resultante=version)
        eventos.publicar("modelo.entrenado", {"version": version, "modelo": ctx["mejor_modelo"],
                                              "r2": float(m["R2"]), "rmse": float(m["RMSE"])})
        log.info("Modelo %s publicado (%s, R2=%.4f)", version, ctx["mejor_modelo"], m["R2"])
        return version
    except Exception as e:
        if id_:
            bd.actualizar_dataset(id_, estado="error", detalle=str(e)[:500])
        raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def preparar():
    v = inicializar()
    registrar_modelo(v, ruta_local(v) if v != "v1" else SEMILLA_DIR)


if __name__ == "__main__":
    preparar()
    eventos.consumir("datos.nuevos", "worker.entrenamiento", entrenar)
