"""Servicio XAI (Agente 5): aportes SHAP de una predicción."""
import numpy as np
import shap
from fastapi import HTTPException

from servicios.comun.esquemas import Entrada
from servicios.comun.modelo import ModeloVigente
from servicios.comun.web import crear_app

modelo = ModeloVigente()
app = crear_app("Explicabilidad (XAI)", modelo=modelo, recargar_con_eventos=True)
_explicador = {"version": None, "obj": None}


def explicador():
    v = modelo.recargar()
    if _explicador["version"] != v:
        _explicador["obj"] = shap.TreeExplainer(modelo.bundle["modelo"])
        _explicador["version"] = v
    return _explicador["obj"]


@app.get("/health")
def health():
    return {"servicio": "xai", "estado": "ok", "modelo": modelo.version}


@app.post("/explain")
def explain(e: Entrada, top: int = 0):
    exp = explicador()
    try:
        x = modelo.vector(e.pais, e.anio, e.casos_anio_anterior, e.variables)
    except KeyError:
        raise HTTPException(404, f"País no encontrado: {e.pais}")
    except ValueError as err:
        raise HTTPException(422, str(err))
    valores = np.array(exp.shap_values(x)).reshape(-1)
    base = float(np.ravel(exp.expected_value)[0])
    cols = modelo.bundle["feature_cols"]
    aportes = sorted(
        ({"variable": c, "valor": float(x[0, i]), "aporte": round(float(valores[i]), 2)}
         for i, c in enumerate(cols)),
        key=lambda d: abs(d["aporte"]), reverse=True)
    return {
        "pais": e.pais, "anio": e.anio,
        "valor_base": round(base, 2),
        "prediccion": round(base + float(valores.sum()), 2),
        "aportes": aportes[:top] if top > 0 else aportes,
        "version_modelo": modelo.version,
    }
