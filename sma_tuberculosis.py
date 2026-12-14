#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
 SISTEMA MULTIAGENTE (SMA) PARA EL MONITOREO Y PREDICCIoN CUANTITATIVA
 DE LA EPIDEMIA DE TUBERCULOSIS BASADO EN MACHINE LEARNING DE REGRESIoN
================================================================================
 Universidad Nacional Mayor de San Marcos
 Facultad de Ingenieria de Sistemas e Informatica
 Grupo 6  |  Doctorado en Ciencias de la Computacion & Salud Publica

 Dataset: Global Tuberculosis Report: Case Notifications - WHO (2019)
 Variable objetivo: c_newinc (total de casos nuevos, recaidas y casos con
                    historial de tratamiento previo desconocido)

 Arquitectura de agentes (segun TG - Aporte):
   Agente 1  - Recoleccion e integracion de datos
   Agente 2  - Preprocesamiento de datos
   Nucleo    - Sistema multiagente colaborativo (3a / 3b / 3c)
        3a  - Estimacion clinica cuantitativa mediante regresion ML
        3b  - Monitoreo espacial georreferenciado (agregacion por pais)
        3c  - Prediccion de propagacion (tendencia temporal)
   Agente 4  - Inferencia y toma de decision
   Agente 5  - Explicabilidad XAI (SHAP)
   Agente 6  - Visualizacion e interfaz dashboard

 Modelos de regresion:
   Ridge Regression        (caja blanca, linea base interpretable)
   Extra Trees Regressor   (caja negra, mejor desempeno - recomendado)
   AdaBoost Regressor      (caja negra, menor desempeno)

 Salidas:
   metricas_tbc_regresion.csv   - metricas MAE/MSE/RMSE/R2 por modelo
   predicciones_test.csv        - predicciones del mejor modelo en test
   importancia_variables.csv    - importancia de variables (SHAP)
   dashboard_interactivo_tbc.html - dashboard estatico interactivo
================================================================================
"""

import os
import re
import glob
import json
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# Carpeta donde vive este script (para encontrar el CSV sin importar el cwd)
try:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    SCRIPT_DIR = os.getcwd()

from sklearn.model_selection import train_test_split, cross_val_score, KFold, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor, AdaBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

RANDOM_STATE = 42
TARGET = "c_newinc"


# =============================================================================
# UTILIDADES DE LOG
# =============================================================================
def log(agente, mensaje):
    """Imprime un mensaje con la etiqueta del agente que lo emite."""
    print(f"  [{agente:<28}] {mensaje}")


def banner(texto):
    print("\n" + "=" * 78)
    print(f" {texto}")
    print("=" * 78)


# =============================================================================
# AGENTE 1 - RECOLECCIoN E INTEGRACIoN DE DATOS
# =============================================================================
class Agente1_Recoleccion:
    """
    Responsable de cargar, consolidar y organizar los datos desde el archivo
    fuente. Verifica la integridad del dataset, normaliza los nombres de las
    columnas (extrayendo el codigo corto de la OMS entre parentesis) e
    identifica las columnas relevantes para el flujo posterior.
    """

    def __init__(self, ruta_csv):
        self.ruta_csv = ruta_csv

    @staticmethod
    def _nombre_corto(col):
        m = re.findall(r"\(([a-zA-Z0-9_]+)\)\s*$", col)
        return m[-1] if m else col

    def ejecutar(self):
        banner("AGENTE 1 - RECOLECCIoN E INTEGRACIoN DE DATOS")
        df = pd.read_csv(self.ruta_csv)
        log("Agente 1", f"Archivo cargado: {os.path.basename(self.ruta_csv)}")
        log("Agente 1", f"Dimensiones originales: {df.shape[0]} filas x {df.shape[1]} columnas")

        # Normalizar nombres de columnas al codigo corto de la OMS
        df = df.rename(columns={c: self._nombre_corto(c) for c in df.columns})
        log("Agente 1", "Columnas normalizadas al codigo corto OMS (ej. c_newinc, hiv_art)")

        # Verificacion de integridad minima
        assert "Entity" in df.columns and "Year" in df.columns, "Faltan columnas clave Entity/Year"
        assert TARGET in df.columns, f"No se encontro la variable objetivo {TARGET}"

        n_paises = df["Entity"].nunique()
        anio_min, anio_max = int(df["Year"].min()), int(df["Year"].max())
        log("Agente 1", f"Paises/entidades: {n_paises}  |  Rango temporal: {anio_min}-{anio_max}")
        log("Agente 1", f"Nulos en variable objetivo '{TARGET}': {int(df[TARGET].isna().sum())}")
        log("Agente 1", "Integridad verificada. Datos listos para preprocesamiento.")

        self.meta = {"n_paises": n_paises, "anio_min": anio_min, "anio_max": anio_max,
                     "filas_orig": df.shape[0], "cols_orig": df.shape[1]}
        return df


# =============================================================================
# AGENTE 2 - PREPROCESAMIENTO DE DATOS
# =============================================================================
class Agente2_Preprocesamiento:
    """
    Ejecuta limpieza de datos: elimina registros sin la variable objetivo,
    descarta columnas que constituyen una descomposicion directa del objetivo
    (para evitar fuga de informacion), selecciona los predictores de programa
    con mejor cobertura, codifica el pais (Entity) e imputa valores faltantes.
    Genera el conjunto de datos listo para el entrenamiento y la particion
    80/20 entrenamiento-prueba.
    """

    # Prefijos/columnas que son desagregaciones directas de c_newinc (fuga)
    LEAK_PREFIXES = ("new_", "newrel_", "ret_rel", "newinc_rdx", "rdxsurvey")
    LEAK_EXACT = {"new_ep", "new_sp", "new_sn", "new_labconf",
                  "new_clindx", "new_oth", "new_su"}

    def __init__(self, n_predictores=12, test_size=0.20):
        self.n_predictores = n_predictores
        self.test_size = test_size

    def _es_fuga(self, c):
        if c in (TARGET, "Entity", "Year"):
            return False
        return c.startswith(self.LEAK_PREFIXES) or c in self.LEAK_EXACT

    def ejecutar(self, df):
        banner("AGENTE 2 - PREPROCESAMIENTO DE DATOS")

        # 1) Eliminar registros sin objetivo
        n0 = len(df)
        df = df.dropna(subset=[TARGET]).reset_index(drop=True)
        log("Agente 2", f"Registros sin objetivo eliminados: {n0 - len(df)} (quedan {len(df)})")

        # 1b) Variable de rezago temporal (memoria entre anios del mismo pais).
        #     Sin esto, cada fila pais-anio es independiente y el modelo no puede
        #     aprender tendencia real; con el lag, el modelo si "sabe" de donde
        #     viene el pais antes de estimar el anio actual/futuro.
        df = df.sort_values(["Entity", "Year"]).reset_index(drop=True)
        df["c_newinc_lag1"] = df.groupby("Entity")[TARGET].shift(1)
        lag_pais_mean = df.groupby("Entity")["c_newinc_lag1"].transform("mean")
        df["c_newinc_lag1"] = df["c_newinc_lag1"].fillna(lag_pais_mean)
        df["c_newinc_lag1"] = df["c_newinc_lag1"].fillna(df[TARGET].median())
        log("Agente 2", "Variable de rezago temporal 'c_newinc_lag1' (casos del "
                        "anio anterior del mismo pais) construida y agregada como "
                        "predictor fijo (permite tendencia temporal real, no solo "
                        "variables de contexto del mismo anio)")

        # 2) Seleccion de predictores no-fuga con mejor cobertura
        candidatos = [c for c in df.columns
                      if c not in (TARGET, "Entity", "Year", "c_newinc_lag1")
                      and not self._es_fuga(c)]
        cobertura = df[candidatos].notna().mean().sort_values(ascending=False)
        predictores = list(cobertura.head(self.n_predictores).index)
        log("Agente 2", "Columnas de descomposicion del objetivo descartadas (anti-fuga)")
        log("Agente 2", f"Predictores de programa seleccionados ({len(predictores)}): {predictores}")

        # 3) Codificacion del pais:
        #    - Entity_freq: cuantos anios de datos tiene el pais (cobertura)
        #    - Entity_id: codificacion por objetivo (target encoding) leave-
        #      one-out del promedio historico de c_newinc del pais. Se usa
        #      leave-one-out (excluyendo la propia fila) para que el numero
        #      no filtre el valor que se quiere predecir hacia el predictor.
        #      Reemplaza la codificacion ordinal anterior (0,1,2... por orden
        #      alfabetico), que no tenia significado numerico real y afectaba
        #      sobre todo a Ridge (modelo lineal, sensible a esa arbitrariedad).
        df["Entity_freq"] = df["Entity"].map(df["Entity"].value_counts())
        _grp_target = df.groupby("Entity")[TARGET]
        _suma_pais = _grp_target.transform("sum")
        _conteo_pais = _grp_target.transform("count")
        df["Entity_id"] = np.where(
            _conteo_pais > 1,
            (_suma_pais - df[TARGET]) / (_conteo_pais - 1),
            df[TARGET].median())
        log("Agente 2", "Pais codificado por frecuencia (Entity_freq) y por "
                        "target encoding leave-one-out del promedio historico "
                        "de casos (Entity_id) — ya no es un indice ordinal "
                        "arbitrario")

        # 4) Matriz de caracteristicas + imputacion por mediana
        feature_cols = ["Year", "Entity_freq", "Entity_id", "c_newinc_lag1"] + predictores
        X = df[feature_cols].copy()
        medianas = X.median()
        X = X.fillna(medianas)
        y = df[TARGET].values.astype(float)
        log("Agente 2", f"Valores faltantes imputados por mediana. Matriz X: {X.shape}")

        # 5) Particion 80/20
        idx = np.arange(len(df))
        Xtr, Xte, ytr, yte, idx_tr, idx_te = train_test_split(
            X, y, idx, test_size=self.test_size, random_state=RANDOM_STATE)
        log("Agente 2", f"Particion 80/20 -> entrenamiento: {len(Xtr)}  prueba: {len(Xte)}")

        self.feature_cols = feature_cols
        self.predictores = predictores
        return {
            "df": df, "X": X, "y": y,
            "Xtr": Xtr, "Xte": Xte, "ytr": ytr, "yte": yte,
            "idx_tr": idx_tr, "idx_te": idx_te,
            "feature_cols": feature_cols,
        }


# =============================================================================
# NuCLEO MULTIAGENTE COLABORATIVO (Agentes 3a / 3b / 3c)
# =============================================================================
class NucleoMultiagente:
    """
    Coordina la interaccion entre los agentes especializados 3a, 3b y 3c
    sobre los datos preprocesados.

      3a  Estimacion clinica cuantitativa  -> entrena los 3 modelos de regresion
      3b  Monitoreo espacial               -> agrega estimaciones por pais
      3c  Prediccion de propagacion        -> analiza la tendencia temporal
    """

    def __init__(self):
        self.modelos = {}
        self.metricas = []

    # --------- Agente 3a: regresion supervisada ---------
    def agente_3a(self, datos):
        banner("NuCLEO MULTIAGENTE -> AGENTE 3a (ESTIMACIoN CLiNICA POR REGRESIoN)")
        Xtr, Xte, ytr, yte = datos["Xtr"], datos["Xte"], datos["ytr"], datos["yte"]

        # Escalado para el modelo lineal (Ridge); los ensambles usan datos crudos
        scaler = StandardScaler().fit(Xtr)
        Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)
        self.scaler = scaler

        definiciones = [
            ("Ridge Regression", "Caja blanca", True,
             Ridge(alpha=1.0, random_state=RANDOM_STATE)),
            ("Extra Trees Regressor", "Caja negra", False,
             ExtraTreesRegressor(n_estimators=70, random_state=RANDOM_STATE,
                                 n_jobs=-1, min_samples_leaf=2)),
            ("AdaBoost Regressor", "Caja negra", False,
             AdaBoostRegressor(n_estimators=100, random_state=RANDOM_STATE)),
        ]

        kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        for nombre, tipo, escalar, modelo in definiciones:
            Xa, Xb = (Xtr_s, Xte_s) if escalar else (Xtr.values, Xte.values)
            modelo.fit(Xa, ytr)
            pred = modelo.predict(Xb)

            mae = mean_absolute_error(yte, pred)
            mse = mean_squared_error(yte, pred)
            rmse = float(np.sqrt(mse))
            r2 = r2_score(yte, pred)
            cv_r2 = cross_val_score(modelo, Xa, ytr, cv=kf, scoring="r2").mean()

            self.modelos[nombre] = {"modelo": modelo, "escalar": escalar, "pred_test": pred}
            self.metricas.append({
                "Modelo": nombre, "Tipo": tipo,
                "MAE": round(mae, 2), "MSE": round(mse, 2),
                "RMSE": round(rmse, 2), "R2": round(r2, 4),
                "CV_R2_KFold5": round(float(cv_r2), 4),
            })
            log("Agente 3a", f"{nombre:<24} | R2={r2:6.4f}  CV-R2={cv_r2:6.4f}  RMSE={rmse:,.0f}")

        return self.metricas

    # --------- Agente 3b: monitoreo espacial ---------
    def agente_3b(self, datos, mejor_modelo):
        banner("NuCLEO MULTIAGENTE -> AGENTE 3b (MONITOREO ESPACIAL POR PAiS)")
        df = datos["df"]
        idx_te = datos["idx_te"]
        pred = self.modelos[mejor_modelo]["pred_test"]

        espacial = pd.DataFrame({
            "Entity": df.loc[idx_te, "Entity"].values,
            "Year": df.loc[idx_te, "Year"].values,
            "real": datos["yte"],
            "estimado": pred,
        })
        resumen = (espacial.groupby("Entity")
                   .agg(casos_estimados=("estimado", "sum"),
                        casos_reales=("real", "sum"),
                        registros=("real", "size"))
                   .sort_values("casos_estimados", ascending=False))
        self.espacial = resumen.reset_index()
        top = self.espacial.head(8)
        log("Agente 3b", "Carga estimada agregada por pais (top-8 en el conjunto de prueba):")
        for _, r in top.iterrows():
            log("Agente 3b", f"  {r['Entity']:<28} estimado={r['casos_estimados']:>12,.0f}")
        return self.espacial

    # --------- Agente 3c: prediccion de propagacion (tendencia) ---------
    def agente_3c(self, datos):
        banner("NuCLEO MULTIAGENTE -> AGENTE 3c (TENDENCIA TEMPORAL DE PROPAGACIoN)")
        df = datos["df"]
        serie = df.groupby("Year")[TARGET].sum()
        # Tendencia lineal global como proxy de propagacion agregada
        anios = serie.index.values.astype(float)
        valores = serie.values.astype(float)
        coef = np.polyfit(anios, valores, 1)
        pendiente = coef[0]
        tendencia = "creciente" if pendiente > 0 else "decreciente"
        self.serie_temporal = serie
        log("Agente 3c", f"Serie temporal agregada {int(anios.min())}-{int(anios.max())} construida")
        log("Agente 3c", f"Tendencia global de notificaciones: {tendencia} "
                         f"({pendiente:,.0f} casos/anio aprox.)")
        return serie

    # --------- Validacion complementaria: GroupKFold por pais ---------
    def agente_3a_validacion_grupo(self, datos, n_splits=5):
        """
        La particion 80/20 de agente_3a es aleatoria POR FILA: un mismo pais
        puede (y suele) aparecer tanto en entrenamiento como en prueba en
        anios distintos. Eso responde "generalizo a un anio nuevo de un pais
        que ya conozco?". Esta validacion agrupa por pais (GroupKFold): en
        cada fold, un pais completo cae SOLO en entrenamiento o SOLO en
        prueba, nunca en ambos. Responde una pregunta mas dificil y mas
        honesta: "generalizo a un pais que el modelo nunca vio?".

        Importante: el 'Entity_id' (target encoding del promedio historico
        del pais) se recalcula EN CADA FOLD usando solo los paises de
        entrenamiento de ese fold. Un pais que cae integro en el fold de
        prueba nunca aporta su propio promedio real -> su Entity_id cae al
        valor global de referencia, exactamente como pasaria con un pais
        genuinamente nuevo en produccion. Si se reusara el Entity_id ya
        calculado de forma global (leave-one-out), se filtraria informacion
        real del pais "no visto" y el resultado seria artificialmente bueno.
        """
        banner("NuCLEO MULTIAGENTE -> VALIDACIoN COMPLEMENTARIA (GROUPKFOLD POR PAiS)")
        df = datos["df"]
        y_full = datos["y"]
        groups = df["Entity"].values
        gkf = GroupKFold(n_splits=n_splits)

        definiciones = [
            ("Ridge Regression", True,
             lambda: Ridge(alpha=1.0, random_state=RANDOM_STATE)),
            ("Extra Trees Regressor", False,
             lambda: ExtraTreesRegressor(n_estimators=70, random_state=RANDOM_STATE,
                                         n_jobs=-1, min_samples_leaf=2)),
            ("AdaBoost Regressor", False,
             lambda: AdaBoostRegressor(n_estimators=100, random_state=RANDOM_STATE)),
        ]
        resultados = {nombre: {"mae": [], "rmse": [], "r2": []} for nombre, _, _ in definiciones}

        for fold_i, (tr_idx, te_idx) in enumerate(gkf.split(df, y_full, groups=groups), 1):
            medias_tr = df.iloc[tr_idx].groupby("Entity")[TARGET].mean()
            mediana_tr = df.iloc[tr_idx][TARGET].median()
            entity_id_fold = df["Entity"].map(medias_tr).fillna(mediana_tr).values

            Xf = datos["X"].copy()
            Xf["Entity_id"] = entity_id_fold
            Xtr, Xte = Xf.iloc[tr_idx], Xf.iloc[te_idx]
            ytr, yte = y_full[tr_idx], y_full[te_idx]

            scaler = StandardScaler().fit(Xtr)
            Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)

            n_paises_test = len(np.unique(groups[te_idx]))
            for nombre, escalar, ctor in definiciones:
                modelo = ctor()
                Xa, Xb = (Xtr_s, Xte_s) if escalar else (Xtr.values, Xte.values)
                modelo.fit(Xa, ytr)
                p = modelo.predict(Xb)
                resultados[nombre]["mae"].append(mean_absolute_error(yte, p))
                resultados[nombre]["rmse"].append(float(np.sqrt(mean_squared_error(yte, p))))
                resultados[nombre]["r2"].append(r2_score(yte, p))
            log("Validacion-grupo", f"Fold {fold_i}/{n_splits} completado "
                                    f"({n_paises_test} paises nunca vistos en este fold)")

        metricas_grupo = []
        for nombre, _, _ in definiciones:
            fila = {
                "Modelo": nombre,
                "MAE_promedio": round(float(np.mean(resultados[nombre]["mae"])), 2),
                "RMSE_promedio": round(float(np.mean(resultados[nombre]["rmse"])), 2),
                "R2_promedio": round(float(np.mean(resultados[nombre]["r2"])), 4),
            }
            metricas_grupo.append(fila)
            log("Validacion-grupo", f"{nombre:<24} | R2={fila['R2_promedio']:6.4f}  "
                                    f"RMSE={fila['RMSE_promedio']:,.0f}")
        return metricas_grupo


# =============================================================================
# AGENTE 4 - INFERENCIA Y TOMA DE DECISIoN
# =============================================================================
class Agente4_Inferencia:
    """
    Consolida las salidas del nucleo, selecciona el modelo de mejor desempeno
    (menor RMSE en prueba) como base de la prediccion y genera el archivo
    predicciones_test.csv. Asigna ademas un nivel de alerta cuantitativo por
    registro, con umbrales derivados de los percentiles reales de c_newinc
    en el dataset completo (no numeros redondos elegidos a mano): BAJO por
    debajo de la mediana, MEDIO hasta el percentil 75, ALTO hasta el
    percentil 95, CRITICO por encima de eso.
    """

    def _calcular_umbrales(self, df):
        s = df[TARGET].dropna()
        umbrales = {
            "p50": float(s.quantile(0.50)),
            "p75": float(s.quantile(0.75)),
            "p95": float(s.quantile(0.95)),
        }
        self.umbrales = umbrales
        log("Agente 4", "Umbrales de alerta calculados sobre percentiles reales "
                        f"del dataset: MEDIO>=p50({umbrales['p50']:,.0f}) "
                        f"ALTO>=p75({umbrales['p75']:,.0f}) "
                        f"CRITICO>=p95({umbrales['p95']:,.0f})")
        return umbrales

    def _nivel_alerta(self, valor):
        u = self.umbrales
        if valor >= u["p95"]:
            return "CRITICO"
        if valor >= u["p75"]:
            return "ALTO"
        if valor >= u["p50"]:
            return "MEDIO"
        return "BAJO"

    def ejecutar(self, nucleo, datos, metricas, ruta_out):
        banner("AGENTE 4 - INFERENCIA Y TOMA DE DECISIoN")

        df_m = pd.DataFrame(metricas)
        mejor = df_m.sort_values("RMSE").iloc[0]["Modelo"]
        log("Agente 4", f"Modelo seleccionado (menor RMSE en prueba): {mejor}")

        df = datos["df"]
        self._calcular_umbrales(df)
        idx_te = datos["idx_te"]
        pred = nucleo.modelos[mejor]["pred_test"]
        real = datos["yte"]

        salida = pd.DataFrame({
            "Entity": df.loc[idx_te, "Entity"].values,
            "Year": df.loc[idx_te, "Year"].values,
            "c_newinc_real": real.astype(float),
            "c_newinc_estimado": np.round(pred, 1),
            "error_absoluto": np.round(np.abs(real - pred), 1),
            "modelo": mejor,
        })
        salida["nivel_alerta"] = salida["c_newinc_estimado"].apply(self._nivel_alerta)
        salida = salida.sort_values("c_newinc_estimado", ascending=False).reset_index(drop=True)

        ruta = os.path.join(ruta_out, "predicciones_test.csv")
        salida.to_csv(ruta, index=False, encoding="utf-8")
        log("Agente 4", f"Predicciones guardadas: predicciones_test.csv ({len(salida)} registros)")

        dist = salida["nivel_alerta"].value_counts().to_dict()
        log("Agente 4", f"Distribucion de niveles de alerta: {dist}")

        # --- Predicciones de los TRES modelos (para comparar en el dashboard) ---
        todos = pd.DataFrame({
            "Entity": df.loc[idx_te, "Entity"].values,
            "Year": df.loc[idx_te, "Year"].values,
            "c_newinc_real": real.astype(float),
        })
        for nombre in nucleo.modelos:
            col = "pred_" + nombre.split()[0]  # pred_Ridge / pred_Extra / pred_AdaBoost
            todos[col] = np.round(nucleo.modelos[nombre]["pred_test"], 1)
        ruta_todos = os.path.join(ruta_out, "predicciones_todos_modelos.csv")
        todos.to_csv(ruta_todos, index=False, encoding="utf-8")
        log("Agente 4", f"Predicciones por modelo guardadas: predicciones_todos_modelos.csv")

        self.mejor_modelo = mejor
        self.predicciones = salida
        return mejor, salida


# =============================================================================
# AGENTE 5 - EXPLICABILIDAD XAI (SHAP)
# =============================================================================
class Agente5_XAI:
    """
    Aplica explicabilidad mediante SHAP sobre el mejor modelo de caja negra
    para interpretar sus predicciones. Si SHAP no esta disponible o resulta
    costoso, recurre a la importancia de variables nativa del modelo basado en
    arboles. Genera el archivo importancia_variables.csv.
    """

    def ejecutar(self, nucleo, datos, mejor_modelo, ruta_out):
        banner("AGENTE 5 - EXPLICABILIDAD XAI (SHAP)")
        modelo = nucleo.modelos[mejor_modelo]["modelo"]
        feature_cols = datos["feature_cols"]
        Xte = datos["Xte"]

        importancia = None
        metodo = None
        shap_bruto = None
        try:
            import shap
            # Muestra para acelerar el calculo de SHAP
            muestra = Xte.sample(min(300, len(Xte)), random_state=RANDOM_STATE)
            explainer = shap.TreeExplainer(modelo)
            shap_values = explainer.shap_values(muestra)
            importancia = np.abs(shap_values).mean(axis=0)
            metodo = "SHAP (TreeExplainer)"
            log("Agente 5", "Valores SHAP calculados sobre muestra de prueba")

            # Guardamos los valores SHAP crudos + el valor de cada variable en
            # esa misma muestra: es lo que necesita el dashboard para pintar
            # un beeswarm (dispersion de efecto por variable), no solo la
            # barra de importancia promedio.
            shap_bruto = pd.DataFrame(
                shap_values, columns=[f"shap_{c}" for c in feature_cols])
            valores_bruto = muestra.reset_index(drop=True)
            valores_bruto.columns = [f"val_{c}" for c in feature_cols]
            shap_bruto = pd.concat([shap_bruto, valores_bruto], axis=1)
            shap_bruto["base_value"] = float(np.mean(explainer.expected_value)) \
                if hasattr(explainer.expected_value, "__len__") \
                else float(explainer.expected_value)
        except Exception as e:
            log("Agente 5", f"SHAP no disponible ({type(e).__name__}); uso importancia nativa")
            importancia = getattr(modelo, "feature_importances_", None)
            metodo = "feature_importances_ (impureza)"
            if importancia is None:
                importancia = np.ones(len(feature_cols)) / len(feature_cols)

        tabla = (pd.DataFrame({"variable": feature_cols, "importancia": importancia})
                 .sort_values("importancia", ascending=False)
                 .reset_index(drop=True))
        tabla["importancia_norm"] = (tabla["importancia"] / tabla["importancia"].sum()).round(4)
        tabla["metodo"] = metodo

        ruta = os.path.join(ruta_out, "importancia_variables.csv")
        tabla.to_csv(ruta, index=False, encoding="utf-8")
        log("Agente 5", f"Importancia guardada: importancia_variables.csv ({metodo})")
        for _, r in tabla.head(6).iterrows():
            log("Agente 5", f"  {r['variable']:<16} {r['importancia_norm']*100:5.1f}%")

        if shap_bruto is not None:
            ruta_bruto = os.path.join(ruta_out, "shap_muestra.csv")
            shap_bruto.to_csv(ruta_bruto, index=False, encoding="utf-8")
            log("Agente 5", f"Valores SHAP crudos guardados: shap_muestra.csv "
                            f"({len(shap_bruto)} filas, para beeswarm y explicacion local)")

        self.importancia = tabla
        return tabla


# =============================================================================
# AGENTE 6 - VISUALIZACIoN E INTERFAZ DASHBOARD
# =============================================================================
class Agente6_Visualizacion:
    """
    Genera el dashboard estatico interactivo (dashboard_interactivo_tbc.html)
    embebiendo los resultados reales del pipeline: metricas comparativas,
    importancia de variables, predicciones destacadas, serie temporal y la
    arquitectura de agentes. El dashboard dinamico equivalente se entrega como
    app_streamlit_tbc.py.
    """

    def ejecutar(self, contexto, ruta_out):
        banner("AGENTE 6 - VISUALIZACIoN E INTERFAZ DASHBOARD")
        from dashboard_builder import construir_html
        ruta = os.path.join(ruta_out, "dashboard_interactivo_tbc.html")
        construir_html(contexto, ruta)
        log("Agente 6", "Dashboard generado: dashboard_interactivo_tbc.html")
        return ruta


# =============================================================================
# ORQUESTADOR DEL SISTEMA MULTIAGENTE
# =============================================================================
class SistemaMultiagenteTB:
    def __init__(self, ruta_csv, ruta_out="."):
        self.ruta_csv = ruta_csv
        self.ruta_out = ruta_out
        os.makedirs(ruta_out, exist_ok=True)

    def correr(self):
        banner("INICIO DEL SISTEMA MULTIAGENTE - TUBERCULOSIS (WHO 2019)")

        a1 = Agente1_Recoleccion(self.ruta_csv)
        df = a1.ejecutar()

        a2 = Agente2_Preprocesamiento(n_predictores=12)
        datos = a2.ejecutar(df)

        # Correlacion entre las 12 variables de programa (analisis exploratorio):
        # ayuda a detectar si dos variables predictoras estan midiendo casi lo
        # mismo (ej. hivtest y hivtest_pos). No afecta el entrenamiento, es
        # solo para la pestana Datos del dashboard.
        corr = datos["X"][a2.predictores].corr().round(3)
        corr.to_csv(os.path.join(self.ruta_out, "correlacion_variables.csv"), encoding="utf-8")
        log("Sistema", "Correlacion entre variables de programa guardada: "
                       "correlacion_variables.csv")

        nucleo = NucleoMultiagente()
        metricas = nucleo.agente_3a(datos)

        a4 = Agente4_Inferencia()
        # 3b/3c necesitan saber el mejor modelo -> primero decision rapida por RMSE
        df_m = pd.DataFrame(metricas)
        mejor_prelim = df_m.sort_values("RMSE").iloc[0]["Modelo"]
        nucleo.agente_3b(datos, mejor_prelim)
        nucleo.agente_3c(datos)

        mejor, predicciones = a4.ejecutar(nucleo, datos, metricas, self.ruta_out)

        a5 = Agente5_XAI()
        importancia = a5.ejecutar(nucleo, datos, mejor, self.ruta_out)

        # Guardar metricas
        ruta_metricas = os.path.join(self.ruta_out, "metricas_tbc_regresion.csv")
        pd.DataFrame(metricas).to_csv(ruta_metricas, index=False, encoding="utf-8")
        log("Sistema", f"Metricas guardadas: metricas_tbc_regresion.csv")

        # Validacion complementaria: GroupKFold por pais (ningun pais aparece
        # a la vez en entrenamiento y prueba dentro de un mismo fold). Mide
        # "generalizo a un pais nunca visto", distinto de la particion 80/20
        # aleatoria por fila ("generalizo a un anio nuevo de un pais conocido").
        metricas_grupo = nucleo.agente_3a_validacion_grupo(datos)
        ruta_metricas_grupo = os.path.join(self.ruta_out, "metricas_validacion_por_pais.csv")
        pd.DataFrame(metricas_grupo).to_csv(ruta_metricas_grupo, index=False, encoding="utf-8")
        log("Sistema", "Metricas de validacion por pais guardadas: "
                       "metricas_validacion_por_pais.csv")

        # ----------------------------------------------------------------- #
        # Persistencia para el PREDICTOR EN VIVO (Agente 6 dinamico)
        #   - modelo entrenado del mejor estimador
        #   - perfil por pais (valores de referencia de cada variable)
        # ----------------------------------------------------------------- #
        self._guardar_modelo(nucleo, datos, a2, mejor, a4.umbrales)

        # Contexto para el dashboard
        contexto = {
            "meta": a1.meta,
            "predictores": a2.predictores,
            "feature_cols": a2.feature_cols,
            "metricas": metricas,
            "mejor_modelo": mejor,
            "predicciones": predicciones,
            "importancia": importancia,
            "espacial": nucleo.espacial,
            "serie_temporal": nucleo.serie_temporal,
            "n_test": len(datos["yte"]),
            "n_train": len(datos["ytr"]),
        }

        a6 = Agente6_Visualizacion()
        a6.ejecutar(contexto, self.ruta_out)

        banner("PIPELINE COMPLETADO")
        log("Sistema", f"Modelo recomendado: {mejor}")
        log("Sistema", "Archivos generados en: " + os.path.abspath(self.ruta_out))
        return contexto

    def _guardar_modelo(self, nucleo, datos, a2, mejor, umbrales):
        """Guarda el mejor modelo y el perfil por pais para predecir en vivo."""
        try:
            import joblib
        except Exception:
            log("Sistema", "joblib no disponible; se omite el guardado del modelo en vivo")
            return

        modelo = nucleo.modelos[mejor]["modelo"]
        escalar = nucleo.modelos[mejor]["escalar"]
        X = datos["X"]
        # estadisticos por variable para construir los deslizadores del predictor
        stats = {}
        for c in a2.predictores + ["c_newinc_lag1"]:
            s = X[c]
            stats[c] = {
                "min": float(s.min()), "p10": float(s.quantile(0.10)),
                "p50": float(s.median()), "p90": float(s.quantile(0.90)),
                "max": float(s.max()),
            }
        bundle = {
            "modelo": modelo,
            "escalar": escalar,
            "scaler": getattr(nucleo, "scaler", None),
            "feature_cols": a2.feature_cols,
            "predictores": a2.predictores,
            "nombre_modelo": mejor,
            "predictor_stats": stats,
            "feature_medians": X.median().to_dict(),
            "umbrales_alerta": umbrales,
        }
        joblib.dump(bundle, os.path.join(self.ruta_out, "modelo_tbc.joblib"), compress=3)
        log("Sistema", "Modelo entrenado guardado: modelo_tbc.joblib")

        # Umbrales tambien como CSV aparte, legible sin cargar el joblib
        pd.DataFrame([umbrales]).to_csv(
            os.path.join(self.ruta_out, "umbrales_alerta.csv"), index=False, encoding="utf-8")
        log("Sistema", "Umbrales de alerta guardados: umbrales_alerta.csv")

        # Perfil por pais: Entity_id, Entity_freq y mediana de cada predictor
        df = datos["df"]
        cols = ["Entity_id", "Entity_freq"] + a2.predictores
        perfil = df.groupby("Entity")[cols].median().reset_index()
        # rango historico real por pais (para contexto del predictor)
        rng = df.groupby("Entity")[TARGET].agg(["min", "max", "mean"]).reset_index()
        rng.columns = ["Entity", "hist_min", "hist_max", "hist_mean"]
        perfil = perfil.merge(rng, on="Entity")

        # Ultimo anio/valor real reportado por pais: sirve como valor por
        # defecto del "casos del anio anterior" en el predictor/simulacion, y
        # como punto de ancla para el modulo de Proyeccion a futuro.
        ultimo = (df.sort_values("Year").groupby("Entity").tail(1)
                  [["Entity", "Year", TARGET]]
                  .rename(columns={"Year": "ultimo_anio_real",
                                   TARGET: "ultimo_valor_real"}))
        perfil = perfil.merge(ultimo, on="Entity", how="left")

        perfil.to_csv(os.path.join(self.ruta_out, "perfiles_pais.csv"),
                      index=False, encoding="utf-8")
        log("Sistema", "Perfil por pais guardado: perfiles_pais.csv")

        # Serie historica real por pais y anio (Entity, Year, c_newinc). Se usa
        # SOLO por el modulo de "Proyeccion a futuro" del dashboard (tendencia
        # lineal simple, independiente del modelo Extra Trees/Ridge/AdaBoost).
        serie_hist = (df[["Entity", "Year", TARGET]]
                      .rename(columns={TARGET: "c_newinc"})
                      .sort_values(["Entity", "Year"]))
        serie_hist.to_csv(os.path.join(self.ruta_out, "serie_historica_pais.csv"),
                          index=False, encoding="utf-8")
        log("Sistema", "Serie historica por pais guardada: serie_historica_pais.csv")



def encontrar_csv(ruta):
    """Localiza el CSV de la OMS aunque el usuario no de la ruta exacta.
    Busca, en orden: la ruta dada, el cwd, la carpeta del script, y por patron."""
    if ruta and os.path.exists(ruta):
        return ruta
    nombre = "Global_Tuberculosis_Report_Case_notifications_-_WHO__2019_.csv"
    bases = [os.getcwd(), SCRIPT_DIR]
    for base in bases:
        cand = os.path.join(base, nombre)
        if os.path.exists(cand):
            return cand
    for base in bases:
        hits = sorted(glob.glob(os.path.join(base, "*[Tt]uberculosis*.csv")))
        if hits:
            return hits[0]
    hits = sorted(glob.glob(os.path.join(SCRIPT_DIR, "*.csv")))
    if hits:
        return hits[0]
    return ruta  # se devuelve para que el error sea claro


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="SMA Tuberculosis - WHO 2019")
    parser.add_argument("--csv", default=None,
                        help="Ruta al CSV de la OMS (si se omite, se busca solo)")
    parser.add_argument("--out", default=os.path.join(SCRIPT_DIR, "salidas_sma"),
                        help="Carpeta de salida (por defecto: salidas_sma junto al script)")
    args = parser.parse_args()

    csv = encontrar_csv(args.csv)
    if not csv or not os.path.exists(csv):
        print("\n  [ERROR] No se encontro el CSV de la OMS.")
        print("  Coloca el archivo 'Global_Tuberculosis_Report_Case_notifications_-_WHO__2019_.csv'")
        print(f"  en esta carpeta: {SCRIPT_DIR}")
        print("  o pasalo con:  python sma_tuberculosis.py --csv \"ruta\\al\\archivo.csv\"\n")
        raise SystemExit(1)

    print(f"\n  CSV detectado: {csv}\n")
    SistemaMultiagenteTB(csv, args.out).correr()
