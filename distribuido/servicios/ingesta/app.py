"""Servicio de Ingesta (Agentes 1 y 2): recibe un CSV nuevo, lo registra y avisa al worker."""
import os
import uuid
from datetime import datetime, timezone

import pandas as pd
from fastapi import File, HTTPException, Query, UploadFile

from servicios.comun import bd, eventos
from servicios.comun.web import crear_app

DATOS_DIR = os.environ.get("DATOS_DIR", "/datos")
MAX_MB = int(os.environ.get("MAX_MB", "50"))
app = crear_app("Ingesta")


@app.get("/health")
def health():
    return {"servicio": "ingesta", "estado": "ok"}


@app.post("/datasets", status_code=202)
async def subir(archivo: UploadFile = File(...)):
    contenido = await archivo.read()
    if len(contenido) > MAX_MB * 1024 * 1024:
        raise HTTPException(413, f"El archivo supera {MAX_MB} MB")
    os.makedirs(DATOS_DIR, exist_ok=True)
    nombre = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}_{uuid.uuid4().hex[:6]}.csv"
    ruta = os.path.join(DATOS_DIR, nombre)
    with open(ruta, "wb") as f:
        f.write(contenido)
    try:
        cab = pd.read_csv(ruta, nrows=5)
    except Exception as e:
        os.remove(ruta)
        raise HTTPException(400, f"CSV ilegible: {e}")
    faltan = sorted({"Entity", "Year"} - set(cab.columns))
    if not any("c_newinc" in str(c) for c in cab.columns):
        faltan.append("c_newinc")
    if faltan:
        os.remove(ruta)
        raise HTTPException(400, f"Faltan columnas: {faltan}")
    d = bd.guardar(bd.Dataset(archivo=nombre))
    publicado = eventos.publicar("datos.nuevos", {"ruta_csv": ruta, "dataset_id": d.id})
    if not publicado:
        bd.actualizar_dataset(d.id, estado="error", detalle="Broker de mensajes no disponible")
    return {"id": d.id, "archivo": nombre, "evento_publicado": publicado,
            "estado": f"/datasets/{d.id}",
            "mensaje": "Datos recibidos; el worker reentrenará el modelo en segundo plano."}


@app.get("/datasets")
def listar(limite: int = Query(20, ge=1, le=200)):
    return bd.ultimos(bd.Dataset, limite)


@app.get("/datasets/{id_}")
def estado(id_: int):
    r = bd.ultimos(bd.Dataset, 1, id=id_)
    if not r:
        raise HTTPException(404, "Dataset no encontrado")
    return r[0]
