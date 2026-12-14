"""El mismo flujo de versiones contra S3 simulado (moto), que imita a MinIO."""
import os

import pytest

moto = pytest.importorskip("moto")


def test_s3_siembra_versiona_y_descarga(entorno, monkeypatch, tmp_path):
    monkeypatch.setenv("S3_BUCKET", "modelos")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "x")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "x")
    from servicios.comun import almacen
    with moto.mock_aws():
        almacen.reiniciar()
        assert isinstance(almacen.almacen(), almacen.AlmacenS3)
        assert almacen.inicializar() == "v1"
        assert almacen.siguiente_version() == "v2"
        carpeta = almacen.ruta_local("v1")
        assert os.path.exists(os.path.join(carpeta, "modelo_tbc.joblib"))
        almacen.almacen().subir(carpeta, "v2")
        almacen.almacen().fijar_actual("v2")
        assert almacen.almacen().versiones() == ["v1", "v2"]

        from servicios.comun.modelo import ModeloVigente
        m = ModeloVigente()
        assert m.recargar() == "v2"


def test_arranque_simultaneo_no_corrompe_el_modelo(entorno):
    """Varios servicios arrancando a la vez: todos deben cargar un modelo completo."""
    from concurrent.futures import ThreadPoolExecutor

    from servicios.comun.modelo import ModeloVigente

    def arrancar(_):
        m = ModeloVigente()
        return m.recargar(), len(m.bundle["feature_cols"])

    with ThreadPoolExecutor(max_workers=8) as ex:
        resultados = list(ex.map(arrancar, range(8)))
    assert {v for v, _ in resultados} == {"v1"}
    assert len({n for _, n in resultados}) == 1
