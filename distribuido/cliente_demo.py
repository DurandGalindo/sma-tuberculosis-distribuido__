"""Demo para la exposicion: consume la API a traves del gateway.

Uso (con los contenedores levantados):
    python distribuido/cliente_demo.py            # predice, explica y muestra tendencia
    python distribuido/cliente_demo.py --subir    # ademas sube el CSV y espera el reentrenamiento
"""
import argparse
import os
import time

import requests

GW = os.environ.get("GATEWAY", "http://localhost:8080")
ENTRADA = {"pais": "Peru", "anio": 2018}


def titulo(t):
    print(f"\n=== {t} ===")


def main(subir):
    titulo("Salud de los servicios")
    for s in ["inferencia", "xai", "monitoreo", "ingesta"]:
        print(s, requests.get(f"{GW}/api/{s}/health", timeout=10).json())

    titulo("POST /api/inferencia/predict")
    print(requests.post(f"{GW}/api/inferencia/predict", json=ENTRADA, timeout=30).json())

    titulo("POST /api/xai/explain (3 variables con mas peso)")
    r = requests.post(f"{GW}/api/xai/explain", json=ENTRADA, timeout=60).json()
    for a in r["aportes"][:3]:
        print(f"  {a['variable']:<16} aporte {a['aporte']:>10}")

    titulo("POST /api/inferencia/predict/lote (Pacto Andino)")
    lote = {"consultas": [{"pais": p, "anio": 2018} for p in ["Peru", "Bolivia", "Ecuador", "Colombia"]]}
    for r in requests.post(f"{GW}/api/inferencia/predict/lote", json=lote, timeout=30).json()["resultados"]:
        print(f"  {r['pais']:<34} {r['casos_estimados']:>8}  {r['nivel_alerta']}")

    titulo("GET /api/monitoreo/series/Peru")
    r = requests.get(f"{GW}/api/monitoreo/series/Peru", params={"horizonte": 3}, timeout=30).json()
    print("ultimo dato real:", r["historico"][-1], "| tendencia anual:", r["tendencia_anual"])
    print("proyeccion:", r["proyeccion"])

    if subir:
        titulo("POST /api/ingesta/datasets  ->  evento datos.nuevos")
        raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        csv = os.path.join(raiz, "Global_Tuberculosis_Report_Case_notifications_-_WHO__2019_.csv")
        antes = requests.get(f"{GW}/api/inferencia/health").json()["modelo"]
        with open(csv, "rb") as f:
            r = requests.post(f"{GW}/api/ingesta/datasets", files={"archivo": f}, timeout=120).json()
        print(r)
        print("Esperando a que el worker publique modelo.entrenado...")
        for _ in range(60):
            time.sleep(5)
            estado = requests.get(f"{GW}/api/ingesta/datasets/{r['id']}").json()["estado"]
            ahora = requests.get(f"{GW}/api/inferencia/health").json()["modelo"]
            print(f"  dataset: {estado:<11} modelo en inferencia: {ahora}")
            if ahora != antes:
                print(f"Inferencia pasó de {antes} a {ahora} sin reiniciarse.")
                print(requests.get(f"{GW}/api/inferencia/modelos").json())
                break
        else:
            print("El worker sigue entrenando; revisa: docker compose logs worker")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--subir", action="store_true")
    main(p.parse_args().subir)
