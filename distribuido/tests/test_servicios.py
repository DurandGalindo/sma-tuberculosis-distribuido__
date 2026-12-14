import importlib

import pytest
from fastapi.testclient import TestClient

PERU = {"pais": "Peru", "anio": 2018}


def cliente(nombre):
    mod = importlib.import_module(f"servicios.{nombre}.app")
    if hasattr(mod, "modelo"):
        mod.modelo.version = None   # cada prueba parte de un almacén nuevo
    return TestClient(mod.app)


def test_inferencia_predice_y_registra(entorno):
    with cliente("inferencia") as c:
        assert c.get("/health").json()["modelo"] == "v1"
        r = c.post("/predict", json=PERU).json()
        assert r["casos_estimados"] > 0 and r["nivel_alerta"] in {"BAJO", "MEDIO", "ALTO", "CRITICO"}
        hist = c.get("/predicciones", params={"pais": "Peru"}).json()
        assert hist[0]["casos_estimados"] == r["casos_estimados"]


def test_inferencia_valida_entrada(entorno):
    with cliente("inferencia") as c:
        assert c.post("/predict", json={"pais": "Narnia", "anio": 2000}).status_code == 404
        assert c.post("/predict", json={"pais": "Peru", "anio": 2030}).status_code == 422
        assert c.post("/predict", json={**PERU, "variables": {"inventada": 1}}).status_code == 422


def test_variables_cambian_la_estimacion(entorno):
    with cliente("inferencia") as c:
        base = c.post("/predict", json=PERU).json()["casos_estimados"]
        alto = c.post("/predict", json={**PERU, "casos_anio_anterior": base * 3}).json()["casos_estimados"]
        assert alto > base


def test_lote(entorno):
    with cliente("inferencia") as c:
        r = c.post("/predict/lote", json={"consultas": [PERU, {"pais": "Chile", "anio": 2018},
                                                         {"pais": "Narnia", "anio": 2018}]}).json()
        assert len(r["resultados"]) == 2 and len(r["errores"]) == 1


def test_xai_suma_coincide_con_prediccion(entorno):
    with cliente("inferencia") as c:
        pred = c.post("/predict", json=PERU).json()["casos_estimados"]
    with cliente("xai") as c:
        r = c.post("/explain", json=PERU).json()
        assert abs(r["prediccion"] - pred) <= 1          # SHAP es aditivo
        assert r["aportes"][0]["variable"] == "c_newinc_lag1"


def test_monitoreo(entorno):
    with cliente("monitoreo") as c:
        r = c.get("/series/Peru", params={"horizonte": 3}).json()
        assert r["historico"][-1]["anio"] == 2018 and len(r["proyeccion"]) == 3
        assert c.get("/carga").json()[0]["pais"] == "India"
        assert c.get("/metricas").json()["particion_80_20"]
        assert c.get("/series/Narnia").status_code == 404


def test_metricas_prometheus(entorno):
    with cliente("inferencia") as c:
        c.get("/health")
        assert "http_requests_total" in c.get("/metrics").text


def test_ingesta_rechaza_csv_invalido(entorno):
    with cliente("ingesta") as c:
        r = c.post("/datasets", files={"archivo": ("x.csv", b"a,b\n1,2\n")})
        assert r.status_code == 400
    assert entorno == []          # no se publica ningún evento


def test_ingesta_registra_y_publica(entorno):
    from conftest import CSV_OMS
    with cliente("ingesta") as c, open(CSV_OMS, "rb") as f:
        r = c.post("/datasets", files={"archivo": ("oms.csv", f)})
        assert r.status_code == 202
        assert c.get(f"/datasets/{r.json()['id']}").json()["estado"] == "recibido"
    assert entorno[0][0] == "datos.nuevos"


@pytest.mark.lento
def test_flujo_completo_de_reentrenamiento(entorno):
    """Ingesta -> worker -> nueva versión -> Inferencia la usa sin reiniciarse."""
    from conftest import CSV_OMS
    from servicios.worker import worker
    worker.preparar()
    with cliente("ingesta") as c, open(CSV_OMS, "rb") as f:
        id_ = c.post("/datasets", files={"archivo": ("oms.csv", f)}).json()["id"]
    clave, msg = entorno[0]
    assert worker.entrenar(msg) == "v2"
    assert entorno[-1][0] == "modelo.entrenado"
    with cliente("ingesta") as c:
        d = c.get(f"/datasets/{id_}").json()
        assert d["estado"] == "listo" and d["version_resultante"] == "v2"
    with cliente("inferencia") as c:
        assert c.post("/predict", json=PERU).json()["version_modelo"] == "v2"
        versiones = [m["version"] for m in c.get("/modelos").json()["versiones"]]
        assert set(versiones) == {"v1", "v2"}
