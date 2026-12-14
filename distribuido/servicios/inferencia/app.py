"""Servicio de Inferencia (Agente 4): estima c_newinc y el nivel de alerta."""
import logging

from fastapi import HTTPException, Query

from servicios.comun import bd
from servicios.comun.esquemas import Entrada, Lote
from servicios.comun.modelo import ModeloVigente
from servicios.comun.web import crear_app

log = logging.getLogger("inferencia")
modelo = ModeloVigente()
app = crear_app("Inferencia", modelo=modelo, recargar_con_eventos=True)


def _estimar(e: Entrada):
    try:
        x = modelo.vector(e.pais, e.anio, e.casos_anio_anterior, e.variables)
    except KeyError:
        raise HTTPException(404, f"País no encontrado: {e.pais}")
    except ValueError as err:
        raise HTTPException(422, str(err))
    estimado = max(float(modelo.bundle["modelo"].predict(x)[0]), 0.0)
    return {
        "pais": e.pais,
        "anio": e.anio,
        "casos_estimados": round(estimado),
        "nivel_alerta": modelo.nivel_alerta(estimado),
        "modelo": modelo.bundle["nombre_modelo"],
        "version_modelo": modelo.version,
    }


def _registrar(r):
    try:  # el registro nunca debe tumbar la prediccion
        bd.guardar(bd.Prediccion(pais=r["pais"], anio=r["anio"], casos_estimados=r["casos_estimados"],
                                 nivel_alerta=r["nivel_alerta"], version_modelo=r["version_modelo"]))
    except Exception as err:
        log.warning("No se pudo registrar la predicción: %s", err)


@app.get("/health")
def health():
    return {"servicio": "inferencia", "estado": "ok", "modelo": modelo.version}


@app.get("/paises")
def paises():
    modelo.recargar()
    return modelo.paises()


@app.post("/predict")
def predict(e: Entrada):
    modelo.recargar()  # respaldo por si se perdió el evento: compara la versión vigente
    r = _estimar(e)
    _registrar(r)
    return r


@app.post("/predict/lote")
def predict_lote(lote: Lote):
    modelo.recargar()
    resultados, errores = [], []
    for e in lote.consultas:
        try:
            resultados.append(_estimar(e))
        except HTTPException as err:
            errores.append({"pais": e.pais, "anio": e.anio, "error": err.detail})
    return {"resultados": resultados, "errores": errores, "version_modelo": modelo.version}


@app.get("/predicciones")
def historial(limite: int = Query(20, ge=1, le=500), pais: str | None = None):
    filtros = {"pais": pais} if pais else {}
    return bd.ultimos(bd.Prediccion, limite, **filtros)


@app.get("/modelos")
def modelos():
    return {"vigente": modelo.version, "versiones": bd.ultimos(bd.Modelo, 50)}
