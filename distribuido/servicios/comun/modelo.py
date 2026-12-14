"""Modelo vigente en memoria, leido del almacen versionado (MinIO/S3 o local)."""
import os
import threading

import joblib
import numpy as np
import pandas as pd

from servicios.comun.almacen import almacen, inicializar, ruta_local


class ModeloVigente:
    """Mantiene el bundle de la version vigente y lo recarga cuando cambia."""

    def __init__(self):
        self._lock = threading.Lock()
        self.version = None
        self.carpeta = None
        self.bundle = None
        self.perfiles = None

    def recargar(self, forzar=False):
        v = almacen().version_actual() or inicializar()
        if forzar or v != self.version:
            carpeta = ruta_local(v)
            bundle = joblib.load(os.path.join(carpeta, "modelo_tbc.joblib"))
            perfiles = pd.read_csv(os.path.join(carpeta, "perfiles_pais.csv"))
            with self._lock:
                self.bundle, self.perfiles, self.carpeta, self.version = bundle, perfiles, carpeta, v
        return self.version

    def leer_csv(self, nombre):
        self.recargar()
        return pd.read_csv(os.path.join(self.carpeta, nombre))

    def paises(self):
        return sorted(self.perfiles["Entity"].tolist())

    def vector(self, pais, anio, casos_anio_anterior=None, variables=None):
        """Arma el vector de entrada igual que el Predictor en vivo de la app."""
        variables = variables or {}
        fila = self.perfiles[self.perfiles["Entity"] == pais]
        if fila.empty:
            raise KeyError(pais)
        fila = fila.iloc[0]
        medianas = self.bundle["feature_medians"]
        desconocidas = set(variables) - set(self.bundle["predictores"])
        if desconocidas:
            raise ValueError(f"Variables no reconocidas: {sorted(desconocidas)}")
        if casos_anio_anterior is None:
            casos_anio_anterior = fila.get("ultimo_valor_real", fila["hist_mean"])
        x = []
        for col in self.bundle["feature_cols"]:
            if col == "Year":
                x.append(float(anio))
            elif col in ("Entity_id", "Entity_freq"):
                x.append(float(fila[col]))
            elif col == "c_newinc_lag1":
                x.append(float(casos_anio_anterior))
            elif col in variables:
                x.append(float(variables[col]))
            else:
                v = fila.get(col, medianas.get(col, 0))
                x.append(float(v) if not pd.isna(v) else float(medianas.get(col, 0)))
        x = np.array(x, dtype=float).reshape(1, -1)
        if self.bundle.get("escalar") and self.bundle.get("scaler") is not None:
            x = self.bundle["scaler"].transform(x)
        return x

    def nivel_alerta(self, v):
        u = self.bundle["umbrales_alerta"]
        if v >= u["p95"]:
            return "CRITICO"
        if v >= u["p75"]:
            return "ALTO"
        if v >= u["p50"]:
            return "MEDIO"
        return "BAJO"
