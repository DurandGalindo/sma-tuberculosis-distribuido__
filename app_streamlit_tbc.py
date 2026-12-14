#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
 SISTEMA MULTIAGENTE PARA EL DIAGNoSTICO, MONITOREO Y PREDICCIoN
 DE LA EPIDEMIA DE TUBERCULOSIS BASADO EN MACHINE LEARNING
 -- Dashboard interactivo (Agente 6) --
 UNMSM - FISI - Grupo 6   |   Dataset: Global TB Report - WHO 2019
================================================================================
 Ejecutar:
     1) python sma_tuberculosis.py --csv <ruta_csv> --out salidas_sma
     2) streamlit run app_streamlit_tbc.py
================================================================================
"""

import os
import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.graph_objects as go
    import plotly.express as px
    PLOTLY = True
except Exception:
    PLOTLY = False

try:
    import joblib
    JOBLIB = True
except Exception:
    JOBLIB = False

try:
    import shap as _shap_lib
    SHAP_OK = True
except Exception:
    SHAP_OK = False

try:
    _APP_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _APP_DIR = os.getcwd()
OUT_DIR = os.environ.get("SMA_OUT") or os.path.join(_APP_DIR, "salidas_sma")

st.set_page_config(page_title="SMA Tuberculosis · WHO 2019",
                   page_icon="🫁", layout="wide")

TEAL = "#0E6E6E"; TEAL_DEEP = "#0A4F4F"; AMBER = "#B45309"; CORAL = "#B91C1C"
st.markdown(f"""
<style>
  /* Fondo claro y texto oscuro forzados (legible aunque la PC este en modo oscuro) */
  .stApp {{ background:#F7F6F2 !important; color:#13211F !important; }}
  .stApp, .stApp p, .stApp li, .stApp label, .stApp span,
  [data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"],
  [data-baseweb="select"] div, .stRadio label, .stSlider label,
  [data-testid="stMetricLabel"] {{ color:#13211F; }}
  [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {{ color:#5a6664 !important; }}
  h1,h2,h3,h4 {{ color:{TEAL_DEEP} !important; letter-spacing:-.01em; }}
  div[data-testid="stMetricValue"] {{ color:{TEAL_DEEP} !important; font-weight:700; }}
  .stTabs [data-baseweb="tab-list"] {{ gap:4px; }}
  .stTabs [data-baseweb="tab"] {{ background:#ECEAE3; border-radius:8px 8px 0 0;
     padding:10px 16px; font-weight:600; color:#13211F; }}
  .stTabs [aria-selected="true"], .stTabs [aria-selected="true"] * {{
     background:{TEAL_DEEP}; color:#fff !important; }}
  /* Tarjetas oscuras de agentes: su texto SI es claro */
  .agent {{ background:#0d2b29; border-radius:10px; padding:14px 16px; height:100%; }}
  .agent, .agent span {{ color:#e7efed !important; }}
  .agent b {{ color:#7fded0 !important; }}
  .pill {{ padding:4px 12px; border-radius:16px; font-weight:700; font-size:13px; }}
  .big {{ font-size:46px; font-weight:800; color:{TEAL_DEEP}; line-height:1; }}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def cargar(out_dir):
    def _r(name):
        p = os.path.join(out_dir, name)
        return pd.read_csv(p) if os.path.exists(p) else None
    return (_r("metricas_tbc_regresion.csv"), _r("predicciones_test.csv"),
            _r("importancia_variables.csv"), _r("predicciones_todos_modelos.csv"),
            _r("perfiles_pais.csv"), _r("serie_historica_pais.csv"),
            _r("metricas_validacion_por_pais.csv"), _r("shap_muestra.csv"),
            _r("correlacion_variables.csv"))


@st.cache_resource
def cargar_modelo(out_dir):
    p = os.path.join(out_dir, "modelo_tbc.joblib")
    if JOBLIB and os.path.exists(p):
        try:
            return joblib.load(p)
        except Exception:
            return None
    return None


(metricas, pred, imp, pred_todos, perfiles, serie_hist, metricas_grupo,
 shap_muestra, corr_vars) = cargar(OUT_DIR)
bundle = cargar_modelo(OUT_DIR)


@st.cache_resource
def cargar_explainer(_modelo):
    if not SHAP_OK:
        return None
    try:
        return _shap_lib.TreeExplainer(_modelo)
    except Exception:
        return None

GLOSARIO = {
    "Year": "Año de notificación",
    "Entity_freq": "Años con datos del país (cobertura histórica)",
    "Entity_id": "Codificación del país por promedio histórico real de casos (target encoding leave-one-out), no un índice arbitrario",
    "hivtest": "Pacientes con TB que tienen prueba de VIH registrada",
    "hivtest_pos": "Pacientes con TB y VIH positivo",
    "ret_tad": "Retratamiento tras abandono",
    "ret_oth": "Otros casos de retratamiento",
    "ret_taf": "Retratamiento tras fracaso",
    "conf_mdr": "Casos MDR-TB (multirresistente) confirmados en laboratorio",
    "notif_foreign": "Casos en personas nacidas en el extranjero",
    "hiv_art": "Pacientes TB-VIH en terapia antirretroviral",
    "rel_in_agesex_flg": "Indicador: recaídas incluidas en el desglose",
    "rdst_new": "Casos nuevos con prueba de resistencia a rifampicina",
    "ret_nrel": "Pacientes previamente tratados (excluye recaídas)",
    "hiv_cpt": "Pacientes TB-VIH en profilaxis con cotrimoxazol",
    "c_newinc_lag1": "Casos notificados (c_newinc) del año anterior en el mismo país",
}

# Umbrales de alerta: se derivan de percentiles reales del dataset (calculados
# una vez en el entrenamiento y guardados en el bundle), no de números fijos
# elegidos a mano. Con fallback a los valores anteriores por si se carga un
# modelo_tbc.joblib de una versión previa sin "umbrales_alerta".
UMBRALES_ALERTA = (bundle or {}).get(
    "umbrales_alerta", {"p50": 1000.0, "p75": 10000.0, "p95": 100000.0})


def nivel_alerta(v):
    if v >= UMBRALES_ALERTA["p95"]: return "CRITICO", CORAL
    if v >= UMBRALES_ALERTA["p75"]: return "ALTO", AMBER
    if v >= UMBRALES_ALERTA["p50"]: return "MEDIO", "#2f6b46"
    return "BAJO", "#6B7A78"


# --------------------------------------------------------------------------- #
# Utilidades compartidas de proyección de tendencia (Tab "Proyección" y
# Tab "Simulación personalizada"). Ajustan una recta simple sobre una ventana
# configurable de años (en vez de todo el histórico completo) para que
# tendencias recientes fuertes no queden diluidas por décadas antiguas muy
# distintas, y extienden esa recta N años hacia adelante con advertencias
# progresivas en vez de un tope duro.
# --------------------------------------------------------------------------- #
VENTANA_OPCIONES = {
    "Últimos 5 años": 5,
    "Últimos 10 años": 10,
    "Últimos 15 años": 15,
    "Todo el histórico": None,
}
HORIZONTE_MAX = 20


def ajustar_tendencia(anios_arr, valores_arr, ventana_anios=None):
    """Ajusta pendiente/intercepto de una recta sobre los últimos
    `ventana_anios` años (o todo el histórico si es None).
    Devuelve pendiente, intercepto, sigma de los residuales, y los
    años/valores realmente usados para el ajuste."""
    orden = np.argsort(anios_arr)
    anios_ord = np.asarray(anios_arr)[orden]
    valores_ord = np.asarray(valores_arr)[orden]
    if ventana_anios and ventana_anios < len(anios_ord):
        anios_fit = anios_ord[-ventana_anios:]
        valores_fit = valores_ord[-ventana_anios:]
    else:
        anios_fit = anios_ord
        valores_fit = valores_ord
    pendiente, intercepto = np.polyfit(anios_fit, valores_fit, 1)
    ajuste_fit = pendiente * anios_fit + intercepto
    residuales = valores_fit - ajuste_fit
    sigma = float(np.std(residuales)) if len(anios_fit) > 2 else 0.0
    return pendiente, intercepto, sigma, anios_fit, valores_fit, ajuste_fit


def proyectar_horizonte(pendiente, intercepto, sigma, anio_desde, horizonte):
    """Extiende la recta ajustada `horizonte` años a partir de `anio_desde`
    (no inclusive). La banda de incertidumbre crece con la raíz del número
    de años proyectados: es una heurística ilustrativa, no un intervalo de
    confianza estadístico riguroso."""
    anios_fut = np.arange(anio_desde + 1, anio_desde + horizonte + 1, dtype=float)
    proy = np.clip(pendiente * anios_fut + intercepto, 0, None)
    pasos = np.arange(1, horizonte + 1)
    banda = sigma * np.sqrt(pasos)
    proy_lo = np.clip(proy - banda, 0, None)
    proy_hi = proy + banda
    return anios_fut, proy, proy_lo, proy_hi


def aviso_horizonte(horizonte, anio_ini_f, anio_fin_f):
    """Advertencias escalonadas según qué tan lejos se proyecta, en vez de
    un tope duro que bloquee al usuario."""
    if horizonte <= 5:
        st.info(f"ℹ️ Proyección de {horizonte} año(s) ({anio_ini_f}-{anio_fin_f}): "
                "horizonte recomendado, confianza razonable para una simple "
                "extrapolación de tendencia.")
    elif horizonte <= 15:
        st.warning(
            f"⚠️ Proyectando {horizonte} años hacia adelante "
            f"({anio_ini_f}-{anio_fin_f}). Más allá de 5 años el error de la "
            "extrapolación crece bastante; trátese como referencia orientativa, "
            "no como cifra exacta.")
    else:
        st.error(
            f"🚨 Proyectando {horizonte} años hacia adelante "
            f"({anio_ini_f}-{anio_fin_f}). Es una extrapolación muy larga: la "
            "incertidumbre es alta y el resultado debe tomarse solo como "
            "escenario ilustrativo, no como pronóstico confiable.")


st.markdown(f"""
<div style="border-bottom:2px solid {TEAL_DEEP};padding-bottom:10px;margin-bottom:6px">
  <div style="font-size:13px;letter-spacing:.16em;text-transform:uppercase;color:{TEAL}">
  Sistema MultiAgente · Machine Learning</div>
  <h1 style="margin:4px 0 0;color:{TEAL_DEEP}">Diagnóstico, monitoreo y predicción de la tuberculosis</h1>
</div>
""", unsafe_allow_html=True)
st.caption("Dataset Global TB Report — WHO 2019 · Variable objetivo: c_newinc "
           "(casos nuevos + recaídas) · UNMSM · FISI · Grupo 6")

if metricas is None or pred is None:
    st.error(f"No se encontraron las salidas en «{OUT_DIR}». Ejecuta primero:  "
             "python sma_tuberculosis.py --csv <ruta_csv> --out salidas_sma")
    st.stop()

mejor = metricas.sort_values("RMSE").iloc[0]["Modelo"]
mrow = metricas.set_index("Modelo").loc[mejor]

# Rango real de años que el modelo vio en entrenamiento/prueba. El predictor en
# vivo NO debe permitir años fuera de este rango: el modelo hace estimación
# dentro de datos conocidos, no forecasting hacia el futuro (ver nota en la
# pestaña "Predictor en vivo").
YEAR_MIN = int(pred["Year"].min()) if pred is not None else 1980
YEAR_MAX = int(pred["Year"].max()) if pred is not None else 2018

tabs = st.tabs(["🏠 Inicio", "🔮 Predictor en vivo", "🤖 Modelos",
                "🔬 Explicabilidad", "🗺️ Monitoreo", "📋 Datos", "📈 Proyección",
                "🏛️ Simulación personalizada"])

# ----------------------------- TAB 1 · INICIO ------------------------------ #
with tabs[0]:
    st.subheader("¿Qué hace este sistema?")
    st.markdown(
        "Seis **agentes** trabajan en cadena: toman el histórico de tuberculosis de la "
        "OMS y estiman cuántos casos nuevos (**c_newinc**) corresponden a un país y año, "
        "explican por qué y lo muestran aquí. Cada agente tiene una tarea:")
    a = st.columns(6)
    agentes = [
        ("1 · Recolección", "Carga e integra los datos de la OMS."),
        ("2 · Preprocesamiento", "Limpia, evita fugas y parte 80/20."),
        ("3 · Núcleo (3a/3b/3c)", "Entrena, mapea y proyecta."),
        ("4 · Inferencia", "Elige el modelo y da alertas."),
        ("5 · XAI / SHAP", "Explica cada predicción."),
        ("6 · Dashboard", "Este tablero interactivo."),
    ]
    for col, (t, d) in zip(a, agentes):
        col.markdown(f"<div class='agent'><b>{t}</b><br><span style='font-size:13px'>{d}</span></div>",
                     unsafe_allow_html=True)
    st.divider()
    st.subheader(f"Resultado principal · modelo {mejor}")
    k = st.columns(4)
    k[0].metric("R² (prueba)", f"{mrow['R2']:.3f}", help="Qué tan bien explica los casos (1 = perfecto)")
    k[1].metric("CV-R² K=5", f"{mrow['CV_R2_KFold5']:.3f}", help="Validación cruzada de 5 pliegues")
    k[2].metric("RMSE", f"{mrow['RMSE']:,.0f}", help="Error típico en casos (menor es mejor)")
    k[3].metric("MAE", f"{mrow['MAE']:,.0f}", help="Error absoluto medio en casos")
    st.info("💡 **Para empezar:** ve a la pestaña **🔮 Predictor en vivo** y prueba a "
            "estimar casos eligiendo un país y moviendo los controles.")
    with st.expander("📖 Glosario de variables (¿qué significa cada dato?)"):
        gdf = pd.DataFrame([(k2, v2) for k2, v2 in GLOSARIO.items()],
                           columns=["Variable", "Significado"])
        st.dataframe(gdf, use_container_width=True, hide_index=True)

# ------------------------- TAB 2 · PREDICTOR ------------------------------- #
with tabs[1]:
    st.subheader("🔮 Predictor en vivo")
    st.markdown("Elige un **país** y un **año**, ajusta las variables y el modelo "
                "estimará los casos de tuberculosis al instante.")
    if bundle is None or perfiles is None:
        st.warning("Para usar el predictor en vivo necesitas **modelo_tbc.joblib** y "
                   "**perfiles_pais.csv**. Vuelve a ejecutar:  "
                   "`python sma_tuberculosis.py --csv <csv> --out salidas_sma`")
    else:
        feature_cols = bundle["feature_cols"]
        predictores = bundle["predictores"]
        stats = bundle["predictor_stats"]
        medians = bundle["feature_medians"]
        modelo = bundle["modelo"]
        if imp is not None:
            orden = [v for v in imp["variable"].tolist() if v in predictores]
        else:
            orden = predictores
        top_sliders = orden[:6]

        izq, der = st.columns([1, 1])
        with izq:
            st.markdown("##### 1) Contexto")
            pais_p = st.selectbox("País", sorted(perfiles["Entity"].tolist()))
            fila = perfiles[perfiles["Entity"] == pais_p].iloc[0]
            anio_p = st.slider("Año", YEAR_MIN, YEAR_MAX, YEAR_MAX,
                               help="El modelo solo aprendió del período "
                               f"{YEAR_MIN}-{YEAR_MAX}. El slider está limitado a ese "
                               "rango a propósito: fuera de él el modelo no puede "
                               "extrapolar de forma confiable.")
            st.caption(f"ℹ️ El modelo estima casos para años con contexto ya "
                      f"reportado ({YEAR_MIN}-{YEAR_MAX}); no proyecta años futuros. "
                      "Para eso usa la pestaña **📈 Proyección** o, en Simulación "
                      "personalizada, el bloque de proyección a futuro.")

            # Casos del año anterior: ahora es la variable con más peso del
            # modelo (c_newinc_lag1). Se autocompleta con el dato real de la
            # OMS si existe para (país, año-1); si no, con el promedio
            # histórico del país.
            fila_prev = serie_hist[(serie_hist["Entity"] == pais_p)
                                   & (serie_hist["Year"] == anio_p - 1)] if serie_hist is not None else None
            if fila_prev is not None and len(fila_prev) > 0:
                lag_default = float(fila_prev["c_newinc"].iloc[0])
            else:
                lag_default = float(fila.get("hist_mean", 0) or 0)
            lag1_p = st.number_input(
                f"Casos del año anterior ({anio_p - 1}) en {pais_p}",
                min_value=0.0, value=lag_default, step=max(round(lag_default / 20, 1), 1.0),
                help="Variable con más peso en el modelo (c_newinc_lag1): "
                "cuántos casos tuvo el país el año inmediatamente anterior. "
                "Se autocompleta con el dato real de la OMS si existe; "
                "edítalo si tienes una cifra propia más actualizada.")

            st.markdown("##### 2) Ajusta las variables clave")
            valores = {}
            for c in top_sliders:
                s = stats[c]
                base = fila.get(c, s["p50"])
                if pd.isna(base):
                    base = s["p50"]
                lo, hi = s["min"], max(s["p90"] * 2, s["max"] * 0.5)
                if hi <= lo:
                    hi = lo + 1
                paso = max((hi - lo) / 100, 1.0)
                valores[c] = st.slider(
                    f"{c} — {GLOSARIO.get(c,'')}",
                    float(lo), float(hi), float(np.clip(base, lo, hi)), step=float(paso))

        x = []
        for col in feature_cols:
            if col == "Year":
                x.append(anio_p)
            elif col == "Entity_id":
                x.append(float(fila["Entity_id"]))
            elif col == "Entity_freq":
                x.append(float(fila["Entity_freq"]))
            elif col == "c_newinc_lag1":
                x.append(float(lag1_p))
            elif col in valores:
                x.append(valores[col])
            else:
                v = fila.get(col, medians.get(col, 0))
                x.append(float(v) if not pd.isna(v) else float(medians.get(col, 0)))
        x = np.array(x, dtype=float).reshape(1, -1)
        if bundle.get("escalar") and bundle.get("scaler") is not None:
            x = bundle["scaler"].transform(x)
        estimado = max(float(modelo.predict(x)[0]), 0)
        nivel, color = nivel_alerta(estimado)

        with der:
            st.markdown("##### 3) Estimación del modelo")
            if PLOTLY:
                hist_max = float(fila.get("hist_max", estimado * 1.5)) or estimado * 1.5
                tope = max(estimado * 1.3, hist_max, 100)
                fig = go.Figure(go.Indicator(
                    mode="gauge+number", value=estimado,
                    number={"font": {"size": 44, "color": TEAL_DEEP}, "valueformat": ",.0f"},
                    gauge={"axis": {"range": [0, tope]}, "bar": {"color": color},
                           "steps": [
                               {"range": [0, UMBRALES_ALERTA["p50"]], "color": "#eef0f0"},
                               {"range": [UMBRALES_ALERTA["p50"], UMBRALES_ALERTA["p75"]], "color": "#e3efe6"},
                               {"range": [UMBRALES_ALERTA["p75"], UMBRALES_ALERTA["p95"]], "color": "#fbe9d4"},
                               {"range": [UMBRALES_ALERTA["p95"], tope], "color": "#f7d6d6"}],
                           "threshold": {"line": {"color": TEAL_DEEP, "width": 3},
                                         "value": float(fila.get("hist_mean", estimado) or 0)}}))
                fig.update_layout(height=260, margin=dict(l=20, r=20, t=10, b=0),
                                  paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig, use_container_width=True)
                st.caption("La línea marca el promedio histórico real del país.")
            else:
                st.markdown(f"<div class='big'>{estimado:,.0f}</div>casos estimados",
                            unsafe_allow_html=True)
            st.markdown(f"Nivel de alerta:&nbsp;&nbsp;<span class='pill' "
                        f"style='background:{color}22;color:{color}'>{nivel}</span>",
                        unsafe_allow_html=True)
            st.caption(
                f"Umbrales por percentiles reales del dataset (no un estándar "
                f"clínico ni de la OMS): MEDIO≥{UMBRALES_ALERTA['p50']:,.0f} · "
                f"ALTO≥{UMBRALES_ALERTA['p75']:,.0f} · "
                f"CRÍTICO≥{UMBRALES_ALERTA['p95']:,.0f} casos.")
            hm = fila.get("hist_mean", np.nan)
            if not pd.isna(hm) and hm > 0:
                dif = (estimado - hm) / hm * 100
                st.metric("Vs. promedio histórico del país", f"{estimado:,.0f}", f"{dif:+.0f}%")
        st.divider()
        st.caption("El predictor usa el modelo entrenado guardado (modelo_tbc.joblib). "
                   "Las variables no mostradas se fijan en el valor típico del país. "
                   f"Alcance: estimación/interpolación dentro de {YEAR_MIN}-{YEAR_MAX} "
                   "(años con contexto reportado por la OMS), no proyección a futuro.")

# --------------------------- TAB 3 · MODELOS ------------------------------- #
with tabs[2]:
    st.subheader("Comparativa de modelos de regresión")
    st.markdown("Tres modelos con distinto grado de interpretabilidad. **Ridge** es la "
                "línea base de *caja blanca*; **Extra Trees** y **AdaBoost** son *cajas "
                "negras* más potentes.")
    met = st.radio("Métrica", ["R2", "CV_R2_KFold5", "RMSE", "MAE"], horizontal=True)
    menor = met in ("RMSE", "MAE")
    st.caption("Menor es mejor" if menor else "Mayor es mejor")
    if PLOTLY:
        dfm = metricas.sort_values(met, ascending=menor)
        colors = [TEAL if m == mejor else "#A9B7B3" for m in dfm["Modelo"]]
        fig = px.bar(dfm, x=met, y="Modelo", orientation="h", text=met)
        fig.update_traces(marker_color=colors, texttemplate="%{text:,.3f}")
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          yaxis_title="", xaxis_title=met)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.bar_chart(metricas.set_index("Modelo")[met], horizontal=True)
    st.dataframe(metricas, use_container_width=True, hide_index=True)
    st.markdown("##### Calidad del ajuste · real vs. estimado")
    st.caption("Cada punto es un país/año del conjunto de prueba. Cuanto más cerca de la "
               "línea diagonal, mejor la estimación.")
    if PLOTLY:
        fig = px.scatter(pred, x="c_newinc_real", y="c_newinc_estimado",
                         hover_data=["Entity", "Year"], opacity=0.5, color="nivel_alerta",
                         color_discrete_map={"CRITICO": CORAL, "ALTO": AMBER,
                                             "MEDIO": "#2f6b46", "BAJO": "#6B7A78"})
        mx = pred["c_newinc_real"].max()
        fig.add_shape(type="line", x0=0, y0=0, x1=mx, y1=mx,
                      line=dict(color=TEAL_DEEP, dash="dash"))
        fig.update_layout(height=420, paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)",
                          xaxis_title="Casos reales", yaxis_title="Casos estimados")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.scatter_chart(pred, x="c_newinc_real", y="c_newinc_estimado")

    st.divider()
    st.markdown("##### Validación complementaria: por país (GroupKFold)")
    st.caption(
        "La comparación de arriba usa una partición **80/20 aleatoria por fila**: "
        "un mismo país puede aparecer tanto en entrenamiento como en prueba, en "
        "años distintos. Responde *'¿generalizo a un año nuevo de un país que ya "
        "conozco?'*. La tabla de abajo usa **GroupKFold agrupando por país**: en "
        "cada una de las 5 particiones, un país completo cae solo en "
        "entrenamiento o solo en prueba, nunca en ambos — responde la pregunta "
        "más exigente *'¿generalizo a un país que el modelo nunca vio?'*. Los "
        "valores son el promedio de las 5 particiones.")
    if metricas_grupo is not None:
        st.dataframe(metricas_grupo, use_container_width=True, hide_index=True)
        st.info(
            "💡 **Hallazgo relevante para la sustentación:** en esta validación "
            "más exigente, **Ridge Regression supera a Extra Trees** (mayor R², "
            "menor RMSE), invirtiendo el resultado de la partición aleatoria. "
            "Interpretación: Extra Trees aprovecha muy bien el promedio "
            "histórico específico de un país cuando ya lo conoce, pero para un "
            "país genuinamente nuevo (sin ese promedio real disponible) generaliza "
            "peor que un modelo lineal simple. Es una limitación real y "
            "documentada del sistema, no un error del pipeline.")
    else:
        st.warning("No se encontró metricas_validacion_por_pais.csv. Vuelve a "
                   "ejecutar el pipeline de entrenamiento para generarlo.")

# ------------------------ TAB 4 · EXPLICABILIDAD --------------------------- #
with tabs[3]:
    st.subheader("🔬 Explicabilidad XAI")
    st.markdown("SHAP responde: **¿qué variables pesan más** cuando el modelo estima los "
                "casos? Así la *caja negra* se vuelve transparente.")
    if imp is not None:
        metodo = imp["metodo"].iloc[0] if "metodo" in imp.columns else "SHAP"
        topN = st.slider("Variables a mostrar", 5, len(imp), min(10, len(imp)))
        t = imp.head(topN).copy()
        t["etiqueta"] = t["variable"].map(lambda v: f"{v} · {GLOSARIO.get(v,'')}")
        if PLOTLY:
            fig = px.bar(t.sort_values("importancia_norm"), x="importancia_norm",
                         y="etiqueta", orientation="h")
            fig.update_traces(marker_color=AMBER, texttemplate="%{x:.1%}", textposition="outside")
            fig.update_layout(height=42 * topN + 60, paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(0,0,0,0)", yaxis_title="",
                              xaxis_title="Importancia relativa", xaxis_tickformat=".0%")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.bar_chart(t.set_index("variable")["importancia_norm"], horizontal=True)
        st.caption(f"Método: {metodo} · archivo importancia_variables.csv")
    else:
        st.info("No se encontró importancia_variables.csv")

    # --------- Explicación local: por qué el modelo dio ESE número --------- #
    st.divider()
    st.markdown("##### 🔎 Explicación local: por qué el modelo dio ese número")
    st.caption(
        "El gráfico de arriba es un promedio global. Este de abajo es distinto: "
        "para un país y año específicos, muestra cuánto sumó o restó **cada "
        "variable** para llegar del valor base (lo que el modelo predice sin "
        "saber nada del caso) hasta la estimación final de ESE país-año.")
    escalar_mejor = bool(bundle.get("escalar")) if bundle else True
    if not (SHAP_OK and bundle and perfiles is not None) or escalar_mejor:
        if escalar_mejor:
            st.info("El modelo actualmente seleccionado (Ridge) es lineal; la "
                    "explicación local tipo cascada está pensada para modelos "
                    "de árboles (Extra Trees/AdaBoost). No se muestra para evitar "
                    "una explicación técnicamente incorrecta.")
        else:
            st.info("Falta la librería SHAP, el modelo entrenado, o "
                    "perfiles_pais.csv para calcular esto.")
    else:
        c1e, c2e = st.columns(2)
        with c1e:
            pais_e = st.selectbox("País", sorted(perfiles["Entity"].tolist()), key="exp_pais")
        with c2e:
            anio_e = st.slider("Año", YEAR_MIN, YEAR_MAX, YEAR_MAX, key="exp_anio")

        fila_e = perfiles[perfiles["Entity"] == pais_e].iloc[0]
        feature_cols = bundle["feature_cols"]
        medians_e = bundle.get("feature_medians", {})
        fila_prev_e = (serie_hist[(serie_hist["Entity"] == pais_e)
                                  & (serie_hist["Year"] == anio_e - 1)]
                       if serie_hist is not None else None)
        lag_e = (float(fila_prev_e["c_newinc"].iloc[0]) if fila_prev_e is not None and len(fila_prev_e) > 0
                 else float(fila_e.get("hist_mean", 0) or 0))

        x_e = []
        for col in feature_cols:
            if col == "Year": x_e.append(float(anio_e))
            elif col == "Entity_id": x_e.append(float(fila_e["Entity_id"]))
            elif col == "Entity_freq": x_e.append(float(fila_e["Entity_freq"]))
            elif col == "c_newinc_lag1": x_e.append(float(lag_e))
            else:
                v = fila_e.get(col, medians_e.get(col, 0))
                x_e.append(float(v) if not pd.isna(v) else float(medians_e.get(col, 0)))
        x_e = np.array(x_e, dtype=float).reshape(1, -1)

        explainer = cargar_explainer(bundle["modelo"])
        if explainer is None:
            st.warning("No se pudo construir el explainer SHAP para este modelo.")
        else:
            shap_row = explainer.shap_values(x_e)[0]
            base_value = float(np.mean(explainer.expected_value)) \
                if hasattr(explainer.expected_value, "__len__") else float(explainer.expected_value)
            estimado_e = base_value + shap_row.sum()

            orden_e = np.argsort(-np.abs(shap_row))
            top_k = 8
            principales = orden_e[:top_k]
            resto = orden_e[top_k:]
            etiquetas = [feature_cols[i] for i in principales]
            valores_e = [shap_row[i] for i in principales]
            if len(resto) > 0:
                etiquetas.append(f"Otras {len(resto)} variables")
                valores_e.append(float(shap_row[resto].sum()))

            if PLOTLY:
                fig_w = go.Figure(go.Waterfall(
                    orientation="v",
                    measure=["absolute"] + ["relative"] * len(etiquetas) + ["total"],
                    x=["Valor base"] + etiquetas + ["Estimación final"],
                    y=[base_value] + valores_e + [0],
                    connector={"line": {"color": "#A9B7B3"}},
                    decreasing={"marker": {"color": CORAL}},
                    increasing={"marker": {"color": TEAL}},
                    totals={"marker": {"color": TEAL_DEEP}},
                ))
                fig_w.update_layout(height=440, paper_bgcolor="rgba(0,0,0,0)",
                                    plot_bgcolor="rgba(0,0,0,0)",
                                    yaxis_title="Casos (c_newinc)",
                                    showlegend=False)
                st.plotly_chart(fig_w, use_container_width=True)
                st.caption(
                    f"Valor base (promedio general del modelo): {base_value:,.0f} · "
                    f"Estimación final para {pais_e} {anio_e}: {estimado_e:,.0f}. "
                    "Barras verdes suman casos, barras rojas restan.")
            else:
                st.dataframe(pd.DataFrame({"Variable": etiquetas, "Efecto SHAP": valores_e}))

    # --------- Vista avanzada: dispersión SHAP (beeswarm) --------- #
    st.divider()
    with st.expander("📊 Vista avanzada: dispersión del efecto por variable (beeswarm)"):
        st.caption(
            "Cada punto es un país-año de la muestra de prueba. La posición "
            "horizontal es cuánto empujó esa variable la predicción hacia "
            "arriba (+) o abajo (−) en ese caso puntual; el color indica si el "
            "valor de la variable era bajo (azul) o alto (rojo) en ese caso. "
            "A diferencia de la barra de importancia promedio, aquí se ve la "
            "**dirección** del efecto, no solo su magnitud.")
        if shap_muestra is None or imp is None:
            st.info("Falta shap_muestra.csv (vuelve a ejecutar el entrenamiento "
                    "con la versión actual del pipeline para generarlo).")
        else:
            n_bee = st.slider("Variables a mostrar", 5, min(15, len(imp)),
                              min(10, len(imp)), key="exp_beeswarm_n")
            feats_bee = imp["variable"].tolist()[:n_bee]
            if PLOTLY:
                rng = np.random.default_rng(42)
                fig_bee = go.Figure()
                for i, feat in enumerate(feats_bee):
                    if f"shap_{feat}" not in shap_muestra.columns:
                        continue
                    vals = shap_muestra[f"val_{feat}"]
                    vmin, vmax = vals.min(), vals.max()
                    norm = ((vals - vmin) / (vmax - vmin)) if vmax > vmin else vals * 0
                    y_j = i + rng.uniform(-0.32, 0.32, size=len(shap_muestra))
                    fig_bee.add_trace(go.Scatter(
                        x=shap_muestra[f"shap_{feat}"], y=y_j, mode="markers",
                        marker=dict(size=5, color=norm, colorscale="RdBu_r",
                                   showscale=(i == 0),
                                   colorbar=dict(title="Valor de la<br>variable") if i == 0 else None,
                                   line=dict(width=0), opacity=0.75),
                        name=feat, showlegend=False,
                        hovertemplate=f"{feat}<br>Efecto SHAP=%{{x:,.0f}}<extra></extra>"))
                fig_bee.update_yaxes(tickmode="array", tickvals=list(range(len(feats_bee))),
                                     ticktext=feats_bee)
                fig_bee.update_layout(height=40 * len(feats_bee) + 100,
                                      paper_bgcolor="rgba(0,0,0,0)",
                                      plot_bgcolor="rgba(0,0,0,0)",
                                      xaxis_title="Efecto SHAP sobre la predicción (casos)")
                st.plotly_chart(fig_bee, use_container_width=True)
            else:
                st.warning("Esta vista requiere Plotly.")

# -------------------------- TAB 5 · MONITOREO ------------------------------ #
with tabs[4]:
    st.subheader("🗺️ Monitoreo espacial y temporal")

    st.markdown("##### Mapa mundial")
    metrica_mapa = st.selectbox(
        "Métrica a mostrar en el mapa",
        ["Casos históricos totales (real, todos los años)",
         "Promedio anual histórico (real)",
         "Carga estimada (conjunto de prueba)",
         "Aceleración reciente (pendiente 5 años − pendiente histórica)"],
        key="mon_mapa_metrica")
    if serie_hist is not None:
        if metrica_mapa.startswith("Casos históricos totales"):
            datos_mapa = serie_hist.groupby("Entity")["c_newinc"].sum().reset_index(name="valor")
            escala, titulo_leyenda = "Teal", "Casos totales 1980-2018"
        elif metrica_mapa.startswith("Promedio anual"):
            datos_mapa = serie_hist.groupby("Entity")["c_newinc"].mean().reset_index(name="valor")
            escala, titulo_leyenda = "Teal", "Promedio anual de casos"
        elif metrica_mapa.startswith("Carga estimada"):
            datos_mapa = pred.groupby("Entity")["c_newinc_estimado"].sum().reset_index(name="valor")
            escala, titulo_leyenda = "Oranges", "Casos estimados (test)"
        else:
            filas_m = []
            for pais_a, grp in serie_hist.groupby("Entity"):
                grp = grp.sort_values("Year")
                if len(grp) < 6:
                    continue
                a = grp["Year"].values.astype(float); v = grp["c_newinc"].values.astype(float)
                ph, _, _, _, _, _ = ajustar_tendencia(a, v, None)
                pr, _, _, _, _, _ = ajustar_tendencia(a, v, 5)
                filas_m.append({"Entity": pais_a, "valor": pr - ph})
            datos_mapa = pd.DataFrame(filas_m)
            escala, titulo_leyenda = "RdYlGn_r", "Aceleración (casos/año)"

        if PLOTLY:
            fig_map = px.choropleth(
                datos_mapa, locations="Entity", locationmode="country names",
                color="valor", color_continuous_scale=escala,
                hover_name="Entity", labels={"valor": titulo_leyenda})
            fig_map.update_layout(height=460, margin=dict(l=0, r=0, t=10, b=0),
                                  paper_bgcolor="rgba(0,0,0,0)",
                                  geo=dict(bgcolor="rgba(0,0,0,0)",
                                          showframe=False, showcoastlines=True,
                                          coastlinecolor="#c9d1cd"),
                                  coloraxis_colorbar=dict(title=titulo_leyenda))
            st.plotly_chart(fig_map, use_container_width=True)
            st.caption("Plotly asocia el nombre de país a su código geográfico "
                      "automáticamente; algunos territorios pequeños o con "
                      "nombres no estándar pueden no pintarse en el mapa "
                      "aunque sí tengan datos en las tablas.")
        else:
            st.warning("Este mapa requiere Plotly.")
    else:
        st.warning("No se encontró serie_historica_pais.csv.")

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Carga estimada por país (Agente 3b)")
        st.caption("Suma de las estimaciones del modelo **solo sobre los años de "
                  "cada país que cayeron en el conjunto de prueba** (20% aleatorio), "
                  "no el total histórico real del país.")
        topp = st.slider("Top-N países", 5, 30, 12)
        esp = (pred.groupby("Entity")["c_newinc_estimado"].sum()
               .sort_values(ascending=False).head(topp))
        if PLOTLY:
            fig = px.bar(x=esp.values, y=esp.index, orientation="h")
            fig.update_traces(marker_color=TEAL)
            fig.update_layout(height=38 * topp + 40, paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(0,0,0,0)", yaxis_title="",
                              xaxis_title="Casos estimados (test)",
                              yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.bar_chart(esp, horizontal=True)
    with c2:
        st.markdown("##### Evolución de un país (Agente 3c)")
        pais_m = st.selectbox("País", sorted(perfiles["Entity"].tolist())
                              if perfiles is not None else sorted(pred["Entity"].unique().tolist()),
                              key="mon_pais")
        if serie_hist is not None:
            hist_m = serie_hist[serie_hist["Entity"] == pais_m].sort_values("Year")
            if PLOTLY:
                fig_m = go.Figure()
                fig_m.add_trace(go.Scatter(
                    x=hist_m["Year"], y=hist_m["c_newinc"], mode="lines+markers",
                    name="Histórico real (todos los años)",
                    line=dict(color=TEAL_DEEP)))
                if pred_todos is not None:
                    sp = pred_todos[pred_todos["Entity"] == pais_m].sort_values("Year")
                    for col, nombre, color_l in [
                        ("pred_Extra", "Estimado · Extra Trees", AMBER),
                        ("pred_Ridge", "Estimado · Ridge", "#6B7A78"),
                        ("pred_AdaBoost", "Estimado · AdaBoost", CORAL)]:
                        if col in sp.columns:
                            fig_m.add_trace(go.Scatter(
                                x=sp["Year"], y=sp[col], mode="markers",
                                name=f"{nombre} (años de prueba)",
                                marker=dict(color=color_l, size=9, symbol="diamond")))
                fig_m.update_layout(height=360, paper_bgcolor="rgba(0,0,0,0)",
                                    plot_bgcolor="rgba(0,0,0,0)",
                                    xaxis_title="Año", yaxis_title="Casos (c_newinc)")
                st.plotly_chart(fig_m, use_container_width=True)
            else:
                st.line_chart(hist_m.set_index("Year")["c_newinc"])
            st.caption("Línea = histórico real completo de la OMS (todos los años "
                      "reportados). Marcadores = lo que estimó cada modelo, "
                      "**solo** en los años que le tocaron como conjunto de "
                      "prueba (no todos los años tienen marcador).")
        else:
            st.warning("No se encontró serie_historica_pais.csv.")

    st.divider()
    c3, c4 = st.columns(2)
    with c3:
        st.markdown("##### Cobertura de datos por país")
        st.caption("Cuántos años de los 39 posibles (1980-2018) tiene cada país "
                  "realmente reportados a la OMS. Países con poca cobertura "
                  "tienen predicciones y proyecciones menos confiables.")
        if serie_hist is not None:
            cobertura = (serie_hist.groupby("Entity")["Year"].nunique()
                        .sort_values().rename("años_con_datos").reset_index())
            n_bajos = st.slider("Mostrar los N países con menor cobertura",
                                5, 30, 12, key="mon_cobertura_n")
            cob_top = cobertura.head(n_bajos)
            if PLOTLY:
                fig_c = px.bar(cob_top, x="años_con_datos", y="Entity", orientation="h")
                fig_c.update_traces(marker_color=CORAL)
                fig_c.update_layout(height=32 * n_bajos + 40, paper_bgcolor="rgba(0,0,0,0)",
                                    plot_bgcolor="rgba(0,0,0,0)", yaxis_title="",
                                    xaxis_title="Años con datos reales (de 39 posibles)",
                                    yaxis=dict(autorange="reversed"))
                st.plotly_chart(fig_c, use_container_width=True)
            else:
                st.bar_chart(cob_top.set_index("Entity"), horizontal=True)
        else:
            st.warning("No se encontró serie_historica_pais.csv.")
    with c4:
        st.markdown("##### Error del modelo por país")
        st.caption("Error absoluto medio (MAE) del modelo, agregado por país, "
                  "sobre las filas de ese país que cayeron en el conjunto de "
                  "prueba. Ojo: países con pocas filas de prueba tienen un MAE "
                  "poco estable (una sola predicción mala pesa mucho).")
        n_err = st.slider("Mostrar los N países con mayor error", 5, 30, 12,
                          key="mon_error_n")
        err_pais = (pred.groupby("Entity")
                    .agg(mae=("error_absoluto", "mean"), n_test=("error_absoluto", "size"))
                    .sort_values("mae", ascending=False).head(n_err).reset_index())
        if PLOTLY:
            fig_e = px.bar(err_pais, x="mae", y="Entity", orientation="h",
                           hover_data=["n_test"])
            fig_e.update_traces(marker_color=AMBER)
            fig_e.update_layout(height=32 * n_err + 40, paper_bgcolor="rgba(0,0,0,0)",
                                plot_bgcolor="rgba(0,0,0,0)", yaxis_title="",
                                xaxis_title="MAE (casos)",
                                yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_e, use_container_width=True)
        else:
            st.bar_chart(err_pais.set_index("Entity")["mae"], horizontal=True)
        st.caption("El número entre paréntesis al pasar el cursor (n_test) es "
                  "cuántas filas de ese país se usaron para calcular su MAE.")

    st.divider()
    st.markdown("##### Mapa de calor de cobertura (país × período)")
    st.caption(
        "Cada celda = % de años con dato real reportado en ese período de 5 "
        "años, para el país. Verde oscuro = cobertura completa; blanco/vacío = "
        "sin datos reportados en ese período. Elige países para no saturar la "
        "vista (por defecto, los de menor cobertura total).")
    if serie_hist is not None:
        cobertura_total = serie_hist.groupby("Entity")["Year"].nunique().sort_values()
        default_paises_hm = cobertura_total.head(15).index.tolist()
        paises_hm = st.multiselect("Países a incluir en el mapa de calor",
                                   sorted(serie_hist["Entity"].unique()),
                                   default=default_paises_hm, key="mon_heatmap_paises")
        if paises_hm:
            sh = serie_hist[serie_hist["Entity"].isin(paises_hm)].copy()
            sh["periodo"] = (sh["Year"] // 5 * 5).astype(int)
            sh["periodo"] = sh["periodo"].astype(str) + "-" + (sh["periodo"] + 4).astype(str)
            periodos_orden = sorted(sh["periodo"].unique(),
                                    key=lambda p: int(p.split("-")[0]))
            tabla_cov = (sh.groupby(["Entity", "periodo"])["Year"].nunique()
                        .div(5).clip(upper=1.0).unstack(fill_value=0)
                        .reindex(columns=periodos_orden))
            tabla_cov = tabla_cov.reindex(paises_hm)
            if PLOTLY:
                fig_hm = px.imshow(tabla_cov, color_continuous_scale="Greens",
                                   aspect="auto", labels=dict(color="Cobertura"))
                fig_hm.update_layout(height=32 * len(paises_hm) + 80,
                                     paper_bgcolor="rgba(0,0,0,0)",
                                     xaxis_title="Período (5 años)", yaxis_title="")
                st.plotly_chart(fig_hm, use_container_width=True)
            else:
                st.dataframe(tabla_cov, use_container_width=True)
        else:
            st.info("Selecciona al menos un país.")
    else:
        st.warning("No se encontró serie_historica_pais.csv.")


    st.caption(
        "Compara la pendiente de los **últimos 5 años** de cada país contra la "
        "pendiente de **todo su histórico**. Un país donde la tendencia reciente "
        "es mucho más pronunciada (positiva) que su tendencia histórica puede "
        "merecer atención prioritaria, incluso si su volumen total no es el más "
        "alto.")
    if serie_hist is not None:
        filas_acel = []
        for pais_a, grp in serie_hist.groupby("Entity"):
            grp = grp.sort_values("Year")
            if len(grp) < 6:
                continue
            anios_a = grp["Year"].values.astype(float)
            valores_a = grp["c_newinc"].values.astype(float)
            pend_hist, _, _, _, _, _ = ajustar_tendencia(anios_a, valores_a, None)
            pend_rec, _, _, _, _, _ = ajustar_tendencia(anios_a, valores_a, 5)
            filas_acel.append({
                "Entity": pais_a,
                "Pendiente histórica (casos/año)": round(pend_hist, 1),
                "Pendiente últimos 5 años (casos/año)": round(pend_rec, 1),
                "Aceleración": round(pend_rec - pend_hist, 1),
            })
        tabla_acel = pd.DataFrame(filas_acel).sort_values("Aceleración", ascending=False)
        n_acel = st.slider("Mostrar los N países con mayor aceleración reciente",
                           5, 30, 10, key="mon_acel_n")
        st.dataframe(tabla_acel.head(n_acel), use_container_width=True, hide_index=True)
        st.caption("Aceleración = pendiente reciente − pendiente histórica. "
                  "Positivo y grande = el país está creciendo más rápido "
                  "ahora que en su promedio histórico.")
    else:
        st.warning("No se encontró serie_historica_pais.csv.")

# --------------------------- TAB 6 · DATOS --------------------------------- #
with tabs[5]:
    st.subheader("📋 Datos")
    vista = st.radio(
        "Vista",
        ["Solo conjunto de prueba (evaluación del modelo)",
         "Histórico completo del país (todos los años reales)"],
        horizontal=True, key="datos_vista")
    st.caption(
        "**Conjunto de prueba:** el 20% de filas país-año que el modelo nunca "
        "vio en entrenamiento — sirve para evaluar qué tan bien predice, pero "
        "por país normalmente son pocos años, no todos. **Histórico completo:** "
        "todos los años realmente reportados por la OMS para el país, sin "
        "filtrar por si fueron o no usados como prueba (no incluye la "
        "estimación del modelo, solo el dato real).")

    if vista.startswith("Solo"):
        f1, f2, f3 = st.columns(3)
        with f1:
            rango = st.slider("Años", int(pred["Year"].min()), int(pred["Year"].max()),
                              (int(pred["Year"].min()), int(pred["Year"].max())))
        with f2:
            niv = st.multiselect("Nivel de alerta", sorted(pred["nivel_alerta"].unique()),
                                 default=sorted(pred["nivel_alerta"].unique()))
        with f3:
            pa = st.multiselect("Países", sorted(pred["Entity"].unique()), default=[])
        v = pred[(pred["Year"] >= rango[0]) & (pred["Year"] <= rango[1])]
        if niv: v = v[v["nivel_alerta"].isin(niv)]
        if pa:  v = v[v["Entity"].isin(pa)]
        st.caption(f"{len(v)} registros · modelo {mejor}")
        st.dataframe(
            v[["Entity", "Year", "c_newinc_real", "c_newinc_estimado",
               "error_absoluto", "nivel_alerta"]].sort_values("c_newinc_estimado", ascending=False),
            use_container_width=True, hide_index=True,
            column_config={
                "c_newinc_real": st.column_config.NumberColumn("Real", format="%d"),
                "c_newinc_estimado": st.column_config.NumberColumn("Estimado", format="%.0f"),
                "error_absoluto": st.column_config.NumberColumn("Error abs.", format="%.0f"),
            })
        st.download_button("⬇️ Descargar selección (CSV)",
                           v.to_csv(index=False).encode("utf-8"),
                           file_name="seleccion_predicciones.csv", mime="text/csv")
    else:
        if serie_hist is None:
            st.warning("No se encontró serie_historica_pais.csv.")
        else:
            g1, g2 = st.columns(2)
            with g1:
                rango_h = st.slider("Años", int(serie_hist["Year"].min()),
                                    int(serie_hist["Year"].max()),
                                    (int(serie_hist["Year"].min()), int(serie_hist["Year"].max())),
                                    key="datos_rango_h")
            with g2:
                pa_h = st.multiselect("Países", sorted(serie_hist["Entity"].unique()),
                                      default=[], key="datos_paises_h")
            vh = serie_hist[(serie_hist["Year"] >= rango_h[0]) & (serie_hist["Year"] <= rango_h[1])]
            if pa_h: vh = vh[vh["Entity"].isin(pa_h)]
            st.caption(f"{len(vh)} registros (histórico real completo, no solo prueba)")
            st.dataframe(
                vh.sort_values(["Entity", "Year"]),
                use_container_width=True, hide_index=True,
                column_config={"c_newinc": st.column_config.NumberColumn("c_newinc real", format="%d")})
            st.download_button("⬇️ Descargar histórico completo (CSV)",
                               vh.to_csv(index=False).encode("utf-8"),
                               file_name="historico_completo.csv", mime="text/csv",
                               key="datos_download_h")

    st.divider()
    st.markdown("##### Correlación entre las 12 variables de programa")
    st.caption(
        "Análisis exploratorio: qué tan relacionadas están entre sí las "
        "variables predictoras (no con `c_newinc`, sino entre ellas). Valores "
        "cercanos a 1 o -1 (verde oscuro / rojo oscuro) indican que dos "
        "variables se mueven casi juntas — información redundante para el "
        "modelo. No afecta el entrenamiento ni la selección de variables "
        "(esa se hizo por cobertura de datos), es solo contexto adicional.")
    if corr_vars is not None:
        cv = corr_vars.set_index(corr_vars.columns[0])
        cv.index.name = None
        if PLOTLY:
            fig_corr = px.imshow(cv, color_continuous_scale="RdYlGn", zmin=-1, zmax=1,
                                 text_auto=".2f", aspect="auto")
            fig_corr.update_layout(height=480, paper_bgcolor="rgba(0,0,0,0)",
                                   xaxis_title="", yaxis_title="")
            st.plotly_chart(fig_corr, use_container_width=True)
        else:
            st.dataframe(cv, use_container_width=True)
    else:
        st.warning("No se encontró correlacion_variables.csv. Vuelve a ejecutar "
                   "el pipeline de entrenamiento para generarlo.")

# --------------------- TAB 7 · PROYECCIÓN A FUTURO -------------------------- #
with tabs[6]:
    st.subheader("📈 Proyección a futuro (tendencia histórica)")
    st.info(
        "Este módulo es **independiente del modelo principal** (Ridge / Extra "
        "Trees / AdaBoost). No usa el algoritmo de regresión entrenado ni sus "
        f"variables de contexto: ajusta una **tendencia lineal simple** sobre el "
        f"histórico real ({YEAR_MIN}-{YEAR_MAX}) de cada país y la extiende hacia "
        "adelante. Es una extrapolación estadística de referencia, no una "
        "predicción causal ni una herramienta de decisión clínica o sanitaria."
    )
    if serie_hist is None:
        st.warning("No se encontró **serie_historica_pais.csv**. Vuelve a ejecutar "
                   "el pipeline de entrenamiento (`python sma_tuberculosis.py "
                   "--csv <csv> --out salidas_sma`) para generarlo.")
    else:
        c1p, c2p, c3p = st.columns([1, 1, 1])
        with c1p:
            pais_f = st.selectbox("País", sorted(serie_hist["Entity"].unique().tolist()),
                                  key="proy_pais")
        with c2p:
            ventana_label = st.selectbox(
                "Ventana de años para calcular la tendencia",
                list(VENTANA_OPCIONES.keys()), index=1, key="proy_ventana",
                help="Sobre qué años recientes se ajusta la recta. Usar solo "
                "años recientes evita que décadas antiguas muy distintas "
                "diluyan una tendencia reciente fuerte.")
        with c3p:
            horizonte = st.slider(
                "Años a proyectar hacia adelante", 1, HORIZONTE_MAX, 5,
                help="Sin tope fijo: a partir de 5 años se muestran avisos "
                "cada vez más fuertes en vez de bloquear la proyección.")

        ventana_sel = VENTANA_OPCIONES[ventana_label]

        serie_p = serie_hist[serie_hist["Entity"] == pais_f].sort_values("Year")
        n_pts = len(serie_p)

        if n_pts < 5:
            st.warning(f"**{pais_f}** solo tiene {n_pts} año(s) con datos "
                       "históricos. No hay suficiente información para una "
                       "proyección mínimamente confiable (se recomiendan 5+ años).")
        else:
            anios = serie_p["Year"].values.astype(float)
            valores = serie_p["c_newinc"].values.astype(float)

            pendiente, intercepto, sigma, anios_fit, valores_fit, ajuste_fit = \
                ajustar_tendencia(anios, valores, ventana_sel)

            anio_ini_f = YEAR_MAX + 1
            anio_fin_f = YEAR_MAX + horizonte
            anios_fut, proy, proy_lo, proy_hi = proyectar_horizonte(
                pendiente, intercepto, sigma, YEAR_MAX, horizonte)

            aviso_horizonte(horizonte, anio_ini_f, anio_fin_f)

            if PLOTLY:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=anios, y=valores, mode="markers+lines",
                                         name="Histórico real",
                                         line=dict(color=TEAL_DEEP)))
                fig.add_trace(go.Scatter(x=anios_fit, y=ajuste_fit, mode="lines",
                                         name=f"Tendencia ajustada ({ventana_label.lower()})",
                                         line=dict(color=TEAL, dash="dot")))
                fig.add_trace(go.Scatter(x=anios_fut, y=proy, mode="lines+markers",
                                         name="Proyección",
                                         line=dict(color=AMBER, dash="dash")))
                fig.add_trace(go.Scatter(
                    x=np.concatenate([anios_fut, anios_fut[::-1]]),
                    y=np.concatenate([proy_hi, proy_lo[::-1]]),
                    fill="toself", fillcolor="rgba(180,83,9,0.15)",
                    line=dict(color="rgba(0,0,0,0)"),
                    name="Banda de incertidumbre", showlegend=True))
                fig.update_layout(height=420, paper_bgcolor="rgba(0,0,0,0)",
                                  plot_bgcolor="rgba(0,0,0,0)",
                                  xaxis_title="Año", yaxis_title="Casos (c_newinc)")
                st.plotly_chart(fig, use_container_width=True)
            else:
                tabla_plot = pd.DataFrame({
                    "Year": np.concatenate([anios, anios_fut]),
                    "valor": np.concatenate([valores, proy])})
                st.line_chart(tabla_plot.set_index("Year"))

            st.markdown("##### Valores proyectados")
            tabla = pd.DataFrame({
                "Año": anios_fut.astype(int),
                "Proyección": proy.round(0),
                "Rango bajo": proy_lo.round(0),
                "Rango alto": proy_hi.round(0),
            })
            st.dataframe(tabla, use_container_width=True, hide_index=True)
            st.caption(
                f"Tendencia {'creciente' if pendiente > 0 else 'decreciente'} "
                f"(~{abs(pendiente):,.0f} casos/año) · ajuste lineal simple sobre "
                f"{ventana_label.lower()} ({len(anios_fit)} de {n_pts} años "
                f"disponibles) de histórico real de {pais_f}.")

# --------------------- TAB 8 · SIMULACIÓN PERSONALIZADA --------------------- #
with tabs[7]:
    st.subheader("🏛️ Simulación personalizada de país")
    st.markdown(
        "Pensado para cuando un país tiene **datos propios más actualizados** "
        "que los reportados a la OMS (ej. un ministerio de salud que ya tiene "
        "sus cifras 2018 o de otro año y quiere ver qué pasaría en los años "
        "siguientes). A diferencia del **Predictor en vivo** (que solo deja "
        "ajustar 6 variables clave), aquí se pueden editar **las 12 variables "
        "completas** del modelo para un país que ya existe en el dataset, más "
        "los **casos del año anterior** (la variable con más peso en el modelo)."
    )
    st.info(
        "**Cómo funciona el flujo completo:** primero el modelo entrenado "
        "(Extra Trees) calcula la estimación puntual para el año base que "
        "subas (ej. 2018). Ese resultado se usa como **dato ancla** y, a "
        "partir de él, se ajusta una **tendencia** (mismo motor que la pestaña "
        "📈 Proyección) que se extiende los años que quieras hacia adelante, "
        "sin tope fijo, con avisos que se refuerzan mientras más lejos se "
        "proyecta.")
    st.warning(
        f"⚠️ **Importante sobre el año base:** el modelo (Extra Trees) fue "
        f"entrenado solo hasta {YEAR_MAX} y sus árboles **no extrapolan el "
        "año**: pedirle directamente Year=2025 le daría el mismo resultado "
        f"que Year={YEAR_MAX}, sin ninguna tendencia real. Por eso el slider "
        f"del año base sigue limitado a {YEAR_MIN}-{YEAR_MAX} (donde el "
        "modelo sí es preciso), y los años futuros no salen del Extra Trees "
        "directamente sino de la proyección de tendencia en la sección 4."
    )

    if bundle is None or perfiles is None:
        st.warning("Para usar este módulo necesitas **modelo_tbc.joblib** y "
                   "**perfiles_pais.csv**. Vuelve a ejecutar el pipeline de "
                   "entrenamiento.")
    else:
        feature_cols_sim = bundle["feature_cols"]
        predictores_sim = bundle["predictores"]
        stats_sim = bundle["predictor_stats"]
        medians_sim = bundle["feature_medians"]
        modelo_sim = bundle["modelo"]

        pais_s = st.selectbox("País (debe existir en el dataset de la OMS)",
                              sorted(perfiles["Entity"].tolist()), key="sim_pais")
        fila_s = perfiles[perfiles["Entity"] == pais_s].iloc[0]

        st.markdown("##### 1) Cargar datos actualizados (opcional)")
        cols_plantilla = predictores_sim + ["c_newinc_lag1"]
        c1s, c2s = st.columns([1, 1])
        with c1s:
            plantilla = pd.DataFrame([{c: stats_sim[c]["p50"] for c in cols_plantilla}])
            st.download_button(
                "⬇️ Descargar plantilla CSV",
                plantilla.to_csv(index=False).encode("utf-8"),
                file_name=f"plantilla_variables_{pais_s}.csv", mime="text/csv",
                help=f"Contiene las {len(cols_plantilla)} columnas que el modelo "
                "necesita (12 variables de programa + casos del año anterior), "
                "prellenadas con el valor típico global. Edítala con los "
                "datos reales del país y súbela abajo.")
        with c2s:
            archivo = st.file_uploader("📤 Subir CSV con datos actualizados",
                                       type=["csv"], key="sim_csv")

        overrides = {}
        columnas_ignoradas = []
        if archivo is not None:
            try:
                df_up = pd.read_csv(archivo)
                if len(df_up) == 0:
                    st.error("El CSV está vacío.")
                else:
                    fila_up = df_up.iloc[0]
                    for c in cols_plantilla:
                        if c in df_up.columns and not pd.isna(fila_up[c]):
                            overrides[c] = float(fila_up[c])
                    columnas_ignoradas = [c for c in df_up.columns
                                          if c not in cols_plantilla]
                    st.success(f"✅ Se cargaron {len(overrides)}/{len(cols_plantilla)} "
                              "variables desde el archivo. Las que falten se "
                              "muestran abajo con el valor típico del país como "
                              "default (edítalas si hace falta).")
                    if columnas_ignoradas:
                        st.caption("Columnas del CSV no usadas (no son parte "
                                  f"de las variables del modelo): "
                                  f"{', '.join(columnas_ignoradas)}")
            except Exception as e:
                st.error(f"No se pudo leer el CSV: {e}")

        st.markdown("##### 2) Revisa y ajusta las 12 variables")
        st.caption("Prellenadas con el archivo subido (si aplica) o con el "
                  "valor histórico típico del país. Se marca en rojo si un "
                  "valor queda fuera del rango que el modelo vio en "
                  "entrenamiento (menor confiabilidad).")
        valores_s = {}
        fuera_rango = []
        cols_grid = st.columns(3)
        for i, c in enumerate(predictores_sim):
            s = stats_sim[c]
            base = overrides.get(c, fila_s.get(c, s["p50"]))
            if pd.isna(base):
                base = s["p50"]
            with cols_grid[i % 3]:
                v = st.number_input(
                    f"{c} — {GLOSARIO.get(c, '')}", min_value=0.0,
                    value=float(base), step=max(round(s["p50"] / 20, 1), 1.0),
                    key=f"sim_{c}")
            valores_s[c] = v
            if v < s["min"] or v > s["max"]:
                fuera_rango.append(c)

        anio_s = st.slider("Año base de los datos que estás ingresando",
                           YEAR_MIN, YEAR_MAX, YEAR_MAX, key="sim_anio",
                           help="El año al que corresponden las 12 variables de "
                           "arriba. Debe estar en el rango que el modelo conoce "
                           f"({YEAR_MIN}-{YEAR_MAX}); los años futuros se cubren "
                           "en la sección 4 (proyección), no aquí.")

        s_lag = stats_sim.get("c_newinc_lag1", {"p50": 0, "min": 0, "max": 1e12})
        lag_default_s = overrides.get(
            "c_newinc_lag1",
            fila_s.get("ultimo_valor_real", fila_s.get("hist_mean", s_lag["p50"])))
        if pd.isna(lag_default_s):
            lag_default_s = s_lag["p50"]
        lag_s = st.number_input(
            f"Casos del año anterior ({anio_s - 1}) — c_newinc_lag1",
            min_value=0.0, value=float(lag_default_s),
            step=max(round(s_lag["p50"] / 20, 1), 1.0), key="sim_lag1",
            help="La variable con más peso en el modelo. Se autocompleta con "
            f"el último dato real disponible de {pais_s} en la OMS; edítala "
            "si tu ministerio ya tiene una cifra más reciente para ese año.")
        valores_s["c_newinc_lag1"] = lag_s
        if lag_s < s_lag["min"] or lag_s > s_lag["max"]:
            fuera_rango.append("c_newinc_lag1")

        if fuera_rango:
            st.error("⚠️ Fuera del rango visto en entrenamiento (estimación "
                     "menos confiable): " + ", ".join(fuera_rango))

        x_s = []
        for col in feature_cols_sim:
            if col == "Year":
                x_s.append(float(anio_s))
            elif col == "Entity_id":
                x_s.append(float(fila_s["Entity_id"]))
            elif col == "Entity_freq":
                x_s.append(float(fila_s["Entity_freq"]))
            elif col in valores_s:
                x_s.append(float(valores_s[col]))
            else:
                v = medians_sim.get(col, 0)
                x_s.append(float(v) if not pd.isna(v) else 0.0)
        x_s = np.array(x_s, dtype=float).reshape(1, -1)
        if bundle.get("escalar") and bundle.get("scaler") is not None:
            x_s = bundle["scaler"].transform(x_s)
        estimado_s = max(float(modelo_sim.predict(x_s)[0]), 0)
        nivel_s, color_s = nivel_alerta(estimado_s)

        st.markdown("##### 3) Estimación del modelo para el año base")
        cc1, cc2 = st.columns([1, 1])
        with cc1:
            st.markdown(f"<div class='big'>{estimado_s:,.0f}</div>casos estimados "
                       f"para {pais_s} en {int(anio_s)}",
                       unsafe_allow_html=True)
            st.markdown(f"Nivel de alerta:&nbsp;&nbsp;<span class='pill' "
                       f"style='background:{color_s}22;color:{color_s}'>{nivel_s}"
                       f"</span>", unsafe_allow_html=True)
        with cc2:
            hm_s = fila_s.get("hist_mean", np.nan)
            if not pd.isna(hm_s) and hm_s > 0:
                dif_s = (estimado_s - hm_s) / hm_s * 100
                st.metric(f"Vs. promedio histórico de {pais_s}",
                         f"{estimado_s:,.0f}", f"{dif_s:+.0f}%")
        st.caption("Este bloque hace inferencia puntual sobre el modelo ya "
                  "entrenado (modelo_tbc.joblib); no reentrena ni modifica el "
                  "dataset original, las métricas, ni el SHAP calculado. Este "
                  "valor se usa como dato ancla en la sección siguiente.")

        st.divider()
        st.markdown("##### 4) Proyección a futuro desde este dato")
        st.caption(
            "El valor calculado arriba se agrega como el punto más reciente "
            "de la serie histórica real del país (reemplazando el dato de la "
            f"OMS de {int(anio_s)} si ya existía, o añadiéndose si es un año "
            "nuevo). Sobre esa serie actualizada se ajusta la misma tendencia "
            "que en la pestaña 📈 Proyección y se extiende hacia adelante.")

        if serie_hist is None:
            st.warning("No se encontró **serie_historica_pais.csv**; no se "
                       "puede construir la proyección a futuro.")
        else:
            serie_base = serie_hist[serie_hist["Entity"] == pais_s].sort_values("Year")
            anios_base = serie_base["Year"].values.astype(float)
            valores_base = serie_base["c_newinc"].values.astype(float)

            # Ancla: si el año base ya existe en el histórico, se reemplaza
            # su valor por la estimación fresca del modelo; si no, se añade.
            if anio_s in anios_base:
                idx_reemplazo = np.where(anios_base == float(anio_s))[0][0]
                valores_comb = valores_base.copy()
                valores_comb[idx_reemplazo] = estimado_s
                anios_comb = anios_base
            else:
                anios_comb = np.append(anios_base, float(anio_s))
                valores_comb = np.append(valores_base, estimado_s)

            n_pts_s = len(anios_comb)
            if n_pts_s < 5:
                st.warning(f"**{pais_s}** solo tiene {n_pts_s} año(s) de "
                           "histórico (incluyendo el dato ancla). No hay "
                           "suficiente información para una proyección "
                           "mínimamente confiable (se recomiendan 5+ años).")
            else:
                c1s2, c2s2 = st.columns([1, 1])
                with c1s2:
                    ventana_label_s = st.selectbox(
                        "Ventana de años para calcular la tendencia",
                        list(VENTANA_OPCIONES.keys()), index=1, key="sim_ventana")
                with c2s2:
                    horizonte_s = st.slider(
                        "Años a proyectar desde este dato", 1, HORIZONTE_MAX, 5,
                        key="sim_horizonte",
                        help="Sin tope fijo: a partir de 5 años se muestran "
                        "avisos cada vez más fuertes en vez de bloquear la "
                        "proyección.")

                ventana_sel_s = VENTANA_OPCIONES[ventana_label_s]
                pendiente_s, intercepto_s, sigma_s, anios_fit_s, valores_fit_s, ajuste_fit_s = \
                    ajustar_tendencia(anios_comb, valores_comb, ventana_sel_s)

                anio_desde_s = float(max(anio_s, anios_comb.max()))
                anio_ini_s = int(anio_desde_s) + 1
                anio_fin_s = int(anio_desde_s) + horizonte_s
                anios_fut_s, proy_s, proy_lo_s, proy_hi_s = proyectar_horizonte(
                    pendiente_s, intercepto_s, sigma_s, anio_desde_s, horizonte_s)

                aviso_horizonte(horizonte_s, anio_ini_s, anio_fin_s)

                if PLOTLY:
                    fig_s = go.Figure()
                    fig_s.add_trace(go.Scatter(
                        x=anios_comb, y=valores_comb, mode="markers+lines",
                        name="Histórico (con dato ancla)",
                        line=dict(color=TEAL_DEEP)))
                    fig_s.add_trace(go.Scatter(
                        x=[anio_s], y=[estimado_s], mode="markers",
                        name=f"Ancla · estimación {int(anio_s)}",
                        marker=dict(color=CORAL, size=12, symbol="diamond")))
                    fig_s.add_trace(go.Scatter(
                        x=anios_fit_s, y=ajuste_fit_s, mode="lines",
                        name=f"Tendencia ajustada ({ventana_label_s.lower()})",
                        line=dict(color=TEAL, dash="dot")))
                    fig_s.add_trace(go.Scatter(
                        x=anios_fut_s, y=proy_s, mode="lines+markers",
                        name="Proyección", line=dict(color=AMBER, dash="dash")))
                    fig_s.add_trace(go.Scatter(
                        x=np.concatenate([anios_fut_s, anios_fut_s[::-1]]),
                        y=np.concatenate([proy_hi_s, proy_lo_s[::-1]]),
                        fill="toself", fillcolor="rgba(180,83,9,0.15)",
                        line=dict(color="rgba(0,0,0,0)"),
                        name="Banda de incertidumbre", showlegend=True))
                    fig_s.update_layout(
                        height=420, paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        xaxis_title="Año", yaxis_title="Casos (c_newinc)")
                    st.plotly_chart(fig_s, use_container_width=True)
                else:
                    tabla_plot_s = pd.DataFrame({
                        "Year": np.concatenate([anios_comb, anios_fut_s]),
                        "valor": np.concatenate([valores_comb, proy_s])})
                    st.line_chart(tabla_plot_s.set_index("Year"))

                st.markdown("###### Valores proyectados")
                tabla_s = pd.DataFrame({
                    "Año": anios_fut_s.astype(int),
                    "Proyección": proy_s.round(0),
                    "Rango bajo": proy_lo_s.round(0),
                    "Rango alto": proy_hi_s.round(0),
                })
                st.dataframe(tabla_s, use_container_width=True, hide_index=True)
                st.caption(
                    f"Tendencia {'creciente' if pendiente_s > 0 else 'decreciente'} "
                    f"(~{abs(pendiente_s):,.0f} casos/año) · ajuste lineal simple "
                    f"sobre {ventana_label_s.lower()} ({len(anios_fit_s)} de "
                    f"{n_pts_s} años disponibles, incluyendo el dato ancla) de "
                    f"{pais_s}. Los años proyectados salen de esta tendencia, "
                    "no directamente del Extra Trees.")

st.divider()
st.warning("**Alcance académico:** sistema estrictamente académico y experimental. No "
           "reemplaza el criterio médico ni constituye una herramienta de diagnóstico "
           "clínico o sanitario oficial. La georreferenciación es una representación "
           "analítica con fines ilustrativos.")
st.caption("Ridge / Extra Trees / AdaBoost + SHAP · WHO 2019 · UNMSM · FISI · Grupo 6")
