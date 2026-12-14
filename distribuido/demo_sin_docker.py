"""Demo sin Docker: levanta Inferencia, XAI y Monitoreo como procesos separados.

Uso (desde la carpeta raiz del proyecto, con Python 3.10+):
    pip install -r distribuido/requirements-servicios.txt
    python distribuido/demo_sin_docker.py

Cada servicio es un proceso independiente en su propio puerto y se comunican por HTTP.
Usa SQLite y carpetas locales en lugar de PostgreSQL y MinIO. Sin RabbitMQ no hay
reentrenamiento automatico (para eso, usar Docker). Ctrl+C detiene todo.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
TRABAJO = os.path.join(tempfile.gettempdir(), "sma-demo")
SERVICIOS = {"inferencia": 8001, "xai": 8002, "monitoreo": 8003}

entorno = dict(os.environ,
               PYTHONPATH=AQUI,
               SEMILLA_DIR=os.path.join(RAIZ, "salidas_sma"),
               MODELOS_DIR=os.path.join(TRABAJO, "modelos"),
               CACHE_DIR=os.path.join(TRABAJO, "cache"),
               DATABASE_URL="sqlite:///" + os.path.join(TRABAJO, "sma.db").replace("\\", "/"),
               USAR_EVENTOS="0",
               PYTHONWARNINGS="ignore",
               PROYECTO_DIR=RAIZ)


def pedir(url, cuerpo=None):
    datos = json.dumps(cuerpo).encode() if cuerpo is not None else None
    req = urllib.request.Request(url, data=datos, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def esperar(puerto, segundos=90):
    fin = time.time() + segundos
    while time.time() < fin:
        try:
            return pedir(f"http://localhost:{puerto}/health")
        except Exception:
            time.sleep(1)
    raise RuntimeError(f"El servicio del puerto {puerto} no arrancó; revisa su salida arriba.")


def main():
    os.makedirs(TRABAJO, exist_ok=True)
    procesos = []
    try:
        for nombre, puerto in SERVICIOS.items():
            print(f"Levantando {nombre} en http://localhost:{puerto} ...")
            procesos.append(subprocess.Popen(
                [sys.executable, "-m", "uvicorn", f"servicios.{nombre}.app:app", "--port", str(puerto)],
                env=entorno, cwd=RAIZ))
        for nombre, puerto in SERVICIOS.items():
            print(f"  {nombre}: {esperar(puerto)}")

        peru = {"pais": "Peru", "anio": 2018}
        print("\n=== Inferencia: POST /predict ===")
        print(pedir("http://localhost:8001/predict", peru))
        print("\n=== Inferencia: POST /predict/lote ===")
        lote = {"consultas": [{"pais": p, "anio": 2018} for p in ["Peru", "Bolivia", "Ecuador", "Colombia"]]}
        for r in pedir("http://localhost:8001/predict/lote", lote)["resultados"]:
            print(f"  {r['pais']:<10} {r['casos_estimados']:>8}  {r['nivel_alerta']}")
        print("\n=== XAI: POST /explain (3 variables con más peso) ===")
        for a in pedir("http://localhost:8002/explain?top=3", peru)["aportes"]:
            print(f"  {a['variable']:<16} aporte {a['aporte']:>10}")
        print("\n=== Monitoreo: GET /series/Peru ===")
        s = pedir("http://localhost:8003/series/Peru?horizonte=3")
        print("  último dato real:", s["historico"][-1], "| proyección:", s["proyeccion"])
        print("\nListo. Abre la documentación interactiva para probar en vivo:")
        for nombre, puerto in SERVICIOS.items():
            print(f"  {nombre:<11} http://localhost:{puerto}/docs")
        print("Ctrl+C para detener los servicios.")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for p in procesos:
            p.terminate()


if __name__ == "__main__":
    main()
