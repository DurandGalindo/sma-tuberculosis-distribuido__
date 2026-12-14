import os
import sys

import pytest

AQUI = os.path.dirname(os.path.abspath(__file__))
DISTRIBUIDO = os.path.dirname(AQUI)
PROYECTO = os.path.dirname(DISTRIBUIDO)
sys.path[:0] = [DISTRIBUIDO, PROYECTO]
CSV_OMS = os.path.join(PROYECTO, "Global_Tuberculosis_Report_Case_notifications_-_WHO__2019_.csv")


@pytest.fixture()
def entorno(tmp_path, monkeypatch):
    """Almacén local, caché y SQLite temporales; eventos capturados en memoria."""
    monkeypatch.setenv("MODELOS_DIR", str(tmp_path / "modelos"))
    monkeypatch.setenv("DATOS_DIR", str(tmp_path / "datos"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'bd.sqlite'}")
    monkeypatch.setenv("USAR_EVENTOS", "0")
    monkeypatch.delenv("S3_ENDPOINT", raising=False)
    monkeypatch.delenv("S3_BUCKET", raising=False)
    from servicios.comun import almacen, bd, eventos
    monkeypatch.setattr(almacen, "SEMILLA_DIR", os.path.join(PROYECTO, "salidas_sma"))
    monkeypatch.setattr(almacen, "CACHE_DIR", str(tmp_path / "cache"))
    almacen.reiniciar()
    bd.reiniciar()
    publicados = []
    monkeypatch.setattr(eventos, "publicar", lambda clave, msg: publicados.append((clave, msg)) or True)
    yield publicados
    almacen.reiniciar()
    bd.reiniciar()
