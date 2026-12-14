# Sistema Multiagente para el Diagnóstico, Monitoreo y Predicción de la Tuberculosis

**Universidad Nacional Mayor de San Marcos — FISI — Grupo 6**
Dataset: *Global Tuberculosis Report: Case Notifications — WHO (2019)*
Variable objetivo: `c_newinc` (casos nuevos + recaídas + casos con historial de tratamiento previo desconocido)

---

## Inicio rápido

**Solo ver el tablero:** doble clic en `dashboard_interactivo_tbc.html` (no instala nada, funciona sin internet).

**App interactiva con predictor en vivo:**
- Windows: doble clic en `INICIAR_app_Windows.bat`
- Mac/Linux: `bash iniciar_app_Mac_Linux.sh`

(Requiere Python instalado. La primera vez instala dependencias automáticamente.)

## 1. Arquitectura de 6 agentes

| Agente | Rol |
|---|---|
| **1 · Recolección** | Carga e integra el CSV de la OMS, normaliza columnas, verifica integridad |
| **2 · Preprocesamiento** | Elimina nulos, descarta columnas que son descomposición del target (anti-fuga), codifica país, imputa, parte 80/20 |
| **Núcleo (3a/3b/3c)** | 3a entrena los modelos · 3b agrega carga por país · 3c analiza la tendencia temporal |
| **4 · Inferencia** | Selecciona el modelo de menor RMSE, genera predicciones y niveles de alerta |
| **5 · XAI** | Importancia de variables con **SHAP** (TreeExplainer) |
| **6 · Visualización** | Dashboard HTML estático + app de Streamlit con **predictor en vivo** |

## 2. Modelos y resultados reales (conjunto de prueba, 20 % no visto)

| Modelo | Tipo | R² | CV-R² (K=5) | RMSE | MAE |
|---|---|---|---|---|---|
| Ridge Regression | Caja blanca | 0.473 | 0.450 | 83 629 | 22 574 |
| **Extra Trees Regressor** | **Caja negra** | **0.865** | **0.857** | **42 367** | **7 742** |
| AdaBoost Regressor | Caja negra | 0.809 | 0.702 | 50 367 | 25 349 |

**Modelo recomendado: Extra Trees Regressor** (menor RMSE), con Ridge como línea base interpretable y AdaBoost el ensamble de menor desempeño.

## 3. La app interactiva (Streamlit) — 6 pestañas

- **🏠 Inicio** — explicación didáctica de los 6 agentes y el resultado principal, con glosario de variables.
- **🔮 Predictor en vivo** — eliges país, año y ajustas las variables con deslizadores; el modelo **estima los casos al instante** con un medidor visual y nivel de alerta.
- **🤖 Modelos** — comparación de los 3 modelos (selector de métrica) y gráfico de calidad real vs. estimado.
- **🔬 Explicabilidad** — importancia SHAP con nombres entendibles.
- **🗺️ Monitoreo** — carga por país (Agente 3b) y evolución temporal por país comparando los 3 modelos (Agente 3c).
- **📋 Datos** — tabla de predicciones con filtros y descarga CSV.

## 4. Archivos de salida (`salidas_sma/`)

| Archivo | Contenido |
|---|---|
| `metricas_tbc_regresion.csv` | MAE, MSE, RMSE, R² y CV-R² de los tres modelos |
| `predicciones_test.csv` | Predicciones del mejor modelo + nivel de alerta |
| `predicciones_todos_modelos.csv` | Predicción de los 3 modelos por registro (para comparar) |
| `importancia_variables.csv` | Importancia de variables vía SHAP |
| `perfiles_pais.csv` | Valores de referencia por país (para el predictor en vivo) |
| `modelo_tbc.joblib` | Modelo Extra Trees entrenado (usado por el predictor) |
| `dashboard_interactivo_tbc.html` | Dashboard estático autocontenido |

## 5. Regenerar todo desde cero

```bash
pip install -r requirements.txt
python sma_tuberculosis.py --csv "Global_Tuberculosis_Report_Case_notifications_-_WHO__2019_.csv" --out salidas_sma
streamlit run app_streamlit_tbc.py
```

## 6. Notas metodológicas

- **Anti-fuga de información:** se excluyen como predictores las columnas que son una desagregación directa de `c_newinc` (prefijos `new_`, `newrel_`, `ret_rel`, etc.). Se conservan país, año e indicadores de programa (VIH, MDR/RR, DST, retratamientos).
- **Codificación de país:** frecuencia (`Entity_freq`) + ordinal (`Entity_id`).
- **Imputación:** mediana por columna · **Validación:** 80/20 + K=5.
- El modelo Extra Trees se entrena con `n_estimators=70, min_samples_leaf=2` para mantener R²≈0.865 con un tamaño de archivo reducido (~6 MB), y se guarda comprimido para el predictor en vivo.
- Las métricas están en **unidades de casos**; los valores son grandes porque `c_newinc` llega a ~2 millones en países como India y China.

## 7. Alcance académico

Sistema estrictamente **académico y experimental**. No reemplaza el criterio médico, no es un instrumento de diagnóstico clínico real ni una herramienta sanitaria oficial. La georreferenciación es una representación analítica con fines ilustrativos.
