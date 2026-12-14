# Sistema MultiAgente para Diagnóstico, Monitoreo y Predicción de Tuberculosis

**UNMSM · FISI · Grupo 6**
**Dataset:** Global Tuberculosis Report — Case Notifications, OMS 2019
**Variable objetivo:** `c_newinc` (casos nuevos + recaídas notificados)
**Cobertura temporal:** 1980–2018 · 217 países/entidades

---

## 1. ¿Qué problema resuelve este sistema?

El sistema toma el histórico público de tuberculosis que publica la OMS (variables de programas de salud: pruebas de VIH, retratamientos, resistencia a fármacos, etc.) y entrena modelos de **regresión** para estimar cuántos casos nuevos de tuberculosis (`c_newinc`) corresponde a un país en un año dado, a partir de esas variables de contexto.

No es un sistema de diagnóstico clínico individual (no le dice a un médico si un paciente tiene TB o no). Es una herramienta de **estimación agregada a nivel país-año**, pensada para apoyar monitoreo epidemiológico y planificación, con fines estrictamente académicos.

---

## 2. Arquitectura de agentes

El pipeline de entrenamiento (`sma_tuberculosis.py`) está organizado como una cadena de 6 agentes que se ejecutan en orden:

| Agente | Nombre | Qué hace |
|---|---|---|
| 1 | Recolección | Carga el CSV de la OMS, normaliza nombres de columnas al código corto (ej. `c_newinc`, `hiv_art`), verifica integridad mínima. |
| 2 | Preprocesamiento | Elimina filas sin la variable objetivo, descarta columnas que son desagregaciones directas de `c_newinc` (para evitar fuga de información / *data leakage*), selecciona los 12 predictores de programa con mejor cobertura de datos, codifica el país, construye el rezago temporal `c_newinc_lag1`, imputa valores faltantes por mediana, y separa 80% entrenamiento / 20% prueba. |
| 3a | Estimación clínica | Entrena los 3 modelos de regresión (Ridge, Extra Trees, AdaBoost) y calcula sus métricas. |
| 3b | Monitoreo espacial | Agrega las estimaciones del conjunto de prueba por país (carga estimada). |
| 3c | Tendencia temporal | Construye la serie temporal agregada global y calcula la tendencia general de notificaciones. |
| 4 | Inferencia y decisión | Elige el modelo con menor RMSE en prueba, genera las predicciones finales y asigna niveles de alerta. |
| 5 | Explicabilidad (XAI) | Calcula la importancia de cada variable con SHAP (o importancia nativa del árbol si SHAP falla). |
| 6 | Visualización | Genera el dashboard estático (`dashboard_interactivo_tbc.html`) y alimenta el dashboard dinámico (`app_streamlit_tbc.py`, el que usas en el navegador). |

Todo esto se ejecuta **una sola vez** al correr `python sma_tuberculosis.py`. El resultado se guarda en la carpeta `salidas_sma/` (modelo entrenado, métricas, predicciones, perfiles por país). La app de Streamlit (lo que ves en el navegador) **solo lee esos archivos guardados** — no reentrena nada en vivo.

---

## 3. Las variables del modelo

### 3.1 Variable objetivo

- **`c_newinc`**: casos nuevos de tuberculosis + recaídas notificados por el país en ese año. Es lo que el modelo intenta predecir.

### 3.2 Las 12 variables de programa (predictores seleccionados)

Se eligieron automáticamente como las 12 columnas **no relacionadas con fuga de datos** (es decir, que no son descomposiciones directas de `c_newinc`) con **mejor cobertura** (menos datos faltantes) en el dataset completo:

| Variable | Significado |
|---|---|
| `hivtest` | Pacientes con TB que tienen prueba de VIH registrada |
| `hivtest_pos` | Pacientes con TB y VIH positivo |
| `ret_tad` | Retratamiento tras abandono |
| `ret_oth` | Otros casos de retratamiento |
| `ret_taf` | Retratamiento tras fracaso |
| `conf_mdr` | Casos MDR-TB (multirresistente) confirmados en laboratorio |
| `notif_foreign` | Casos en personas nacidas en el extranjero |
| `hiv_art` | Pacientes TB-VIH en terapia antirretroviral |
| `rel_in_agesex_flg` | Indicador: recaídas incluidas en el desglose |
| `rdst_new` | Casos nuevos con prueba de resistencia a rifampicina |
| `ret_nrel` | Pacientes previamente tratados (excluye recaídas) |
| `hiv_cpt` | Pacientes TB-VIH en profilaxis con cotrimoxazol |

Todas son variables de **programas de salud del mismo año** que se quiere predecir (cuántas pruebas se hicieron, cuántos retratamientos hubo, etc.), no datos futuros ni desagregaciones del propio `c_newinc`.

### 3.3 Variables de contexto (siempre incluidas, no compiten por los 12 cupos)

| Variable | Significado | Por qué se incluye |
|---|---|---|
| `Year` | Año de notificación | Permite al modelo distinguir entre años dentro de 1980-2018 (no permite extrapolar más allá). |
| `Entity_freq` | Cantidad de años con datos del país | Proxy de cobertura histórica: países con más años reportados tienden a tener datos más consistentes. |
| `Entity_id` | Identificador numérico interno del país | Codificación ordinal del país; permite que el modelo "aprenda" patrones específicos de cada país. |
| `c_newinc_lag1` | Casos del **año anterior** del mismo país | Variable de rezago temporal (ver sección 4). Es la variable con más peso del modelo (~92% de la importancia SHAP). |

**Total de variables que entran al modelo: 16** (`Year`, `Entity_freq`, `Entity_id`, `c_newinc_lag1` + las 12 de programa).

---

## 4. El rezago temporal (`c_newinc_lag1`)

Sin esta variable, cada fila país-año se trataba de forma **completamente independiente**: el modelo no sabía "de dónde venía" el país, solo miraba variables de contexto del mismo año. Agregar `c_newinc_lag1` (casos del año inmediatamente anterior del mismo país) le da al modelo la señal más fuerte que existe para este tipo de dato: la continuidad de un país de un año a otro.

**Cómo se calcula:** para cada país, se ordenan sus filas por año y se toma el valor de `c_newinc` de la fila anterior (`shift(1)`). Si un país no tiene año anterior disponible (ej. es su primer año reportado), se rellena con el promedio histórico del propio país; si tampoco existe, con la mediana global.

**Impacto medido:** el R² del mejor modelo subió de 0.86 a 0.97, y el MAE bajó de ~7,700 a ~2,700 casos, al agregar esta variable.

---

## 5. Los 3 modelos de regresión

| Modelo | Tipo | Características |
|---|---|---|
| **Ridge Regression** | Caja blanca (interpretable) | Regresión lineal con regularización L2. Sirve como línea base simple e interpretable, pero no captura relaciones no lineales entre variables. |
| **Extra Trees Regressor** | Caja negra | Ensamble de árboles de decisión aleatorios (*Extremely Randomized Trees*). Es el modelo con mejor desempeño y el que el sistema usa por defecto para todas las estimaciones. |
| **AdaBoost Regressor** | Caja negra | Ensamble secuencial (*boosting*) de árboles débiles. Buen desempeño, pero inferior a Extra Trees en este dataset. |

El sistema **siempre selecciona automáticamente** el modelo con menor RMSE en el conjunto de prueba (hoy: Extra Trees) para todas las estimaciones en vivo (Predictor, Simulación). Los otros dos solo se muestran de forma comparativa en la pestaña Modelos y en el gráfico de Monitoreo.

### Limitación estructural importante: los árboles no extrapolan

Extra Trees y AdaBoost son modelos basados en árboles: dividen el espacio de variables en umbrales fijos vistos durante el entrenamiento. Si se les pide un valor de `Year` que nunca vieron (ej. 2025, cuando el entrenamiento llega hasta 2018), el árbol devuelve el mismo resultado que le daría para el año-tope más alto que sí vio — **no hay extrapolación real hacia el futuro**. Por eso el año base en Predictor en vivo y Simulación personalizada está limitado a 1980-2018; los años futuros se resuelven con el módulo de Proyección (tendencia estadística), no directamente con el Extra Trees.

---

## 6. Pestaña por pestaña

### 🏠 6.1 Inicio

Resumen general: explica los 6 agentes, muestra las métricas principales del modelo ganador (R², CV-R², RMSE, MAE) y un glosario expandible con el significado de cada variable.

### 🔮 6.2 Predictor en vivo

**Qué hace:** estimación puntual de `c_newinc` para **un país y un año específico**, dejando ajustar las 6 variables de programa más importantes (según el ranking SHAP) más el año anterior.

**Por qué solo 6 variables y no las 12:** para que la interfaz sea manejable; las 6 restantes se fijan automáticamente en el valor típico (mediana) del país seleccionado, tomado de `perfiles_pais.csv`.

| Elemento | Qué significa |
|---|---|
| Selector de País | Carga el perfil histórico (medianas, mínimo/máximo/promedio real) de ese país. |
| Slider Año | Limitado a 1980-2018 (rango real de entrenamiento). Cambiar el año sí cambia la predicción (es una variable más del modelo), pero no representa una tendencia temporal causal. |
| Casos del año anterior | Autocompletado con el dato real de la OMS para (país, año−1) si existe; si no, con el promedio histórico del país. Es la variable más influyente en el resultado. |
| Sliders de las 6 variables clave | Rango de cada slider: desde el mínimo visto en entrenamiento hasta un máximo generoso (2× el percentil 90, o la mitad del máximo histórico, lo que sea mayor). |
| Gauge (velocímetro) | Visualiza la estimación puntual. La línea negra marca el **promedio histórico real** del país, para dar contexto de si el resultado está por encima o por debajo de lo usual. |
| Nivel de alerta | Ver tabla de umbrales en la sección 8. |
| "Vs. promedio histórico" | Diferencia porcentual entre la estimación y el promedio histórico real del país. |

### 🤖 6.3 Modelos

Comparación de los 3 modelos entrenados.

**Selector de métrica (radio button):** controla **solo el primer gráfico de barras** (y el texto "mayor/menor es mejor"). La tabla de métricas de abajo siempre muestra las 4 métricas juntas para los 3 modelos, sin importar qué elijas. El segundo gráfico ("Calidad del ajuste") es fijo: siempre grafica las predicciones del mejor modelo (Extra Trees) contra los valores reales, sin depender del selector.

**Métricas explicadas:**

| Métrica | Qué mide | Cómo leerla |
|---|---|---|
| **MAE** (Mean Absolute Error) | Error absoluto promedio, en casos de TB. | "En promedio, el modelo se equivoca por X casos." Fácil de interpretar en la unidad original. |
| **MSE** (Mean Squared Error) | Error cuadrático promedio. | Penaliza mucho más los errores grandes (por elevarlos al cuadrado). Poco intuitivo en unidades originales, se usa sobre todo para comparar modelos entre sí. |
| **RMSE** (Root Mean Squared Error) | Raíz cuadrada del MSE. | Vuelve a la unidad original (casos), pero sigue penalizando más los errores grandes que el MAE. Es el criterio que usa el sistema para elegir el modelo ganador. |
| **R²** | Proporción de la variabilidad de los datos que el modelo logra explicar (0 a 1). | 1 = predicción perfecta; 0 = el modelo no explica nada mejor que predecir siempre el promedio. |
| **CV_R2_KFold5** | R² promediado sobre 5 particiones distintas de validación cruzada. | Más confiable que un solo R² de test, porque no depende de qué filas cayeron por azar en el 20% de prueba. |

**Gráfico "Calidad del ajuste":** cada punto es un país-año del conjunto de prueba. Cuanto más cerca de la línea diagonal (donde real = estimado), mejor la predicción. El color indica el nivel de alerta de ese punto.

### 🔬 6.4 Explicabilidad (XAI)

Muestra qué variables **pesan más, en promedio, para el modelo en general** — no cambia con el país seleccionado (no existe selector de país en esta pestaña) porque es una explicación **global**, no de una predicción individual.

**Cómo se calcula:** SHAP (SHapley Additive exPlanations), método `TreeExplainer`, sobre una muestra fija de 300 filas del conjunto de prueba. Si SHAP no está disponible, cae en la importancia nativa del árbol (`feature_importances_`).

**Slider "Variables a mostrar":** solo controla cuántas barras del ranking se muestran, no recalcula nada.

### 🗺️ 6.5 Monitoreo

Cinco paneles distintos:

1. **Carga estimada por país (Agente 3b):** suma de las estimaciones del modelo **solo sobre los años de cada país que cayeron en el conjunto de prueba** (20% aleatorio) — no es el total histórico real del país, es una muestra.
2. **Evolución de un país (Agente 3c):** línea = histórico real **completo** (todos los años reportados por la OMS para ese país). Marcadores en forma de diamante = lo que estimó cada modelo, pero **solo en los años que le tocaron como conjunto de prueba** (por eso no hay un marcador en cada año).
3. **Cobertura de datos por país:** cuántos años de los 39 posibles (1980-2018) tiene cada país realmente reportados. Países con poca cobertura (ej. territorios pequeños) tienen predicciones y proyecciones menos confiables.
4. **Error del modelo por país (MAE):** error absoluto medio agregado por país, sobre sus filas de prueba. Ojo: países con pocas filas de prueba tienen un MAE poco estable (una sola predicción mala pesa mucho en el promedio).
5. **Alerta de aceleración reciente:** compara la pendiente de tendencia de los **últimos 5 años** de cada país contra la pendiente de **todo su histórico**. Un país con aceleración alta está creciendo mucho más rápido ahora que en su promedio histórico — útil para priorizar atención incluso si su volumen total no es el más alto.

### 📋 6.6 Datos

Selector de vista:
- **Solo conjunto de prueba:** el 20% de filas país-año que el modelo nunca vio en entrenamiento (útil para evaluar desempeño real, pero por país normalmente son pocos años, no todos).
- **Histórico completo del país:** todos los años realmente reportados por la OMS, sin filtrar por si fueron o no usados como prueba (no incluye estimación del modelo, solo el dato real).

### 📈 6.7 Proyección a futuro

**Independiente del modelo principal.** No usa Ridge/Extra Trees/AdaBoost ni sus variables de contexto: ajusta una **tendencia lineal simple** (`y = pendiente × año + intercepto`) sobre el histórico real de un país y la extiende hacia adelante.

| Control | Qué hace |
|---|---|
| Ventana de años para la tendencia | Cuántos años recientes usar para calcular la pendiente (5/10/15/todo el histórico). Usar solo años recientes evita que décadas antiguas muy distintas (ej. los 80s-90s) diluyan una tendencia reciente real. |
| Años a proyectar | Sin tope fijo (hasta 20). En vez de bloquear, el sistema muestra avisos progresivos: verde (≤5 años), amarillo (6-15), rojo (>15). |
| Banda de incertidumbre | Heurística ilustrativa: crece con la raíz cuadrada del número de años proyectados (`sigma × √pasos`), recortada en 0 (no puede haber casos negativos). **No es un intervalo de confianza estadístico riguroso**, es una referencia visual de que la incertidumbre aumenta con la distancia. |

### 🏛️ 6.8 Simulación personalizada

Pensada para cuando un país tiene datos propios más actualizados que los reportados a la OMS. Flujo en 4 partes:

1. **Cargar datos actualizados (opcional):** plantilla CSV descargable con las 12 variables de programa + `c_newinc_lag1`; se puede subir un CSV propio que sobreescribe los valores por defecto.
2. **Revisar y ajustar las 12 variables + año anterior:** igual que Predictor en vivo pero con las 12 variables completas visibles, no solo 6. Se marca en rojo cualquier valor fuera del rango que el modelo vio en entrenamiento (menor confiabilidad).
3. **Estimación del modelo para el año base:** el Extra Trees calcula el resultado puntual para el año que elijas (limitado a 1980-2018, la misma limitación estructural de la sección 5). Este resultado se guarda como **dato ancla**.
4. **Proyección a futuro desde este dato:** el dato ancla se inserta en la serie histórica real del país (reemplazando el valor de la OMS de ese año si ya existía, o añadiéndose si es un año nuevo), y sobre esa serie actualizada se aplica el mismo motor de tendencia de la pestaña Proyección — mismos controles de ventana, horizonte sin tope fijo, y avisos progresivos.

---

## 7. Niveles de alerta

Se calculan sobre el volumen estimado de `c_newinc`, con los mismos umbrales en todas las pestañas:

| Nivel | Umbral | Color |
|---|---|---|
| CRÍTICO | ≥ 100,000 casos | Rojo |
| ALTO | ≥ 10,000 casos | Ámbar |
| MEDIO | ≥ 1,000 casos | Verde |
| BAJO | < 1,000 casos | Gris |

---

## 8. Archivos que genera el pipeline (`salidas_sma/`)

| Archivo | Contenido | Quién lo usa |
|---|---|---|
| `modelo_tbc.joblib` | Modelo entrenado (Extra Trees) + estadísticas de cada variable + medianas globales | Predictor en vivo, Simulación personalizada |
| `perfiles_pais.csv` | Mediana de cada variable por país, rango histórico real (min/max/promedio), último año y valor real reportado | Predictor en vivo, Simulación personalizada |
| `serie_historica_pais.csv` | Serie completa (Entity, Year, c_newinc) de **todos** los años reales reportados | Proyección, Simulación personalizada, Monitoreo, Datos (vista histórico completo) |
| `predicciones_test.csv` | Predicciones del mejor modelo, **solo sobre el 20% de prueba** | Modelos, Monitoreo (carga por país), Datos (vista test) |
| `predicciones_todos_modelos.csv` | Predicciones de los 3 modelos, solo sobre el 20% de prueba | Monitoreo (evolución de un país) |
| `metricas_tbc_regresion.csv` | MAE/MSE/RMSE/R²/CV-R² de los 3 modelos | Inicio, Modelos |
| `importancia_variables.csv` | Ranking SHAP de importancia de variables | Explicabilidad |
| `dashboard_interactivo_tbc.html` | Versión estática exportable del dashboard | Reporte/entrega |

---

## 9. Alcance y limitaciones (léase antes de presentar resultados)

- **Es un sistema académico y experimental.** No reemplaza el criterio médico ni es una herramienta de diagnóstico clínico o sanitario oficial.
- **La "predicción" es estimación de corte transversal**, no una serie de tiempo verdadera dentro del rango 1980-2018 (Predictor en vivo, Simulación paso 3). La verdadera proyección hacia el futuro vive en el módulo de tendencia (Proyección, Simulación paso 4), que es estadística simple, no aprendizaje automático.
- **Los paneles de Monitoreo y la pestaña Modelos usan solo el 20% de prueba**, no el histórico completo — importante al interpretar "carga por país" o "evolución de un país" en su versión de puntos de prueba.
- **La banda de incertidumbre de Proyección es heurística**, no un intervalo estadístico riguroso.
- **`c_newinc_lag1` domina la predicción (~92% de la importancia)**, lo cual es correcto y esperado, pero significa que el modelo se apoya fuertemente en "el año pasado se parece al actual" más que en relaciones complejas entre las demás variables de programa.
