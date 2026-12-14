"""Servicio de Monitoreo (Agentes 3b y 3c): serie histórica, carga y tendencia por país."""
import numpy as np
from fastapi import HTTPException, Query

from servicios.comun.modelo import ModeloVigente
from servicios.comun.web import crear_app

modelo = ModeloVigente()
app = crear_app("Monitoreo", modelo=modelo, recargar_con_eventos=True)


@app.get("/health")
def health():
    return {"servicio": "monitoreo", "estado": "ok", "modelo": modelo.version}


@app.get("/series/{pais}")
def series(pais: str, horizonte: int = Query(5, ge=0, le=20), ventana: int = Query(10, ge=3, le=40)):
    s = modelo.leer_csv("serie_historica_pais.csv")
    s = s[s["Entity"] == pais].sort_values("Year")
    if s.empty:
        raise HTTPException(404, f"País no encontrado: {pais}")
    rec = s.tail(ventana)
    if len(rec) >= 2:
        pendiente, intercepto = np.polyfit(rec["Year"], rec["c_newinc"], 1)
    else:
        pendiente, intercepto = 0.0, float(rec["c_newinc"].iloc[-1])
    ultimo = int(s["Year"].max())
    proy = [{"anio": a, "casos_tendencia": max(round(pendiente * a + intercepto), 0)}
            for a in range(ultimo + 1, ultimo + 1 + horizonte)]
    return {
        "pais": pais,
        "historico": [{"anio": int(a), "casos": float(c)} for a, c in zip(s["Year"], s["c_newinc"])],
        "tendencia_anual": round(float(pendiente), 1),
        "proyeccion": proy,
        "nota": "Proyección por tendencia lineal, independiente del modelo de ML.",
    }


@app.get("/carga")
def carga(anio: int = 2018, top: int = Query(10, ge=1, le=250)):
    s = modelo.leer_csv("serie_historica_pais.csv")
    s = s[s["Year"] == anio].nlargest(top, "c_newinc")
    return [{"pais": p, "casos": float(c)} for p, c in zip(s["Entity"], s["c_newinc"])]


@app.get("/metricas")
def metricas():
    """Métricas de validación del modelo vigente (partición 80/20 y por país)."""
    return {
        "version_modelo": modelo.version,
        "particion_80_20": modelo.leer_csv("metricas_tbc_regresion.csv").to_dict("records"),
        "por_pais": modelo.leer_csv("metricas_validacion_por_pais.csv").to_dict("records"),
    }
