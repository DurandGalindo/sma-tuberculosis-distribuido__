# SMA Tuberculosis · Versión distribuida (prototipo v2)

Esta carpeta convierte el sistema multiagente original (un solo proceso de Python)
en un sistema distribuido. Cada agente pasa a ser un microservicio en su propio contenedor.
Los servicios exponen APIs REST, los agentes se avisan por eventos con RabbitMQ, los registros
van a PostgreSQL y los modelos se guardan versionados en MinIO (compatible con S3).
El código de machine learning **no se reescribió**: los servicios reutilizan
`sma_tuberculosis.py`, `modelo_tbc.joblib` y `app_streamlit_tbc.py` tal como están.

![Arquitectura propuesta](docs/arquitectura_propuesta.png)

## Servicios

| Contenedor | Agente(s) | Qué hace | Ruta en el gateway |
|---|---|---|---|
| `gateway` (Nginx) | – | Punto de entrada único, reparte carga entre réplicas, limita a 20 peticiones/s por IP | `http://localhost:8080` |
| `frontend` (Streamlit) | 6 | La app original, siempre con la versión vigente del modelo | `/app/` |
| `inferencia` (FastAPI, 2 réplicas) | 4 | `POST /predict`, `POST /predict/lote`, `GET /predicciones`, `GET /modelos`, `GET /paises` | `/api/inferencia/` |
| `xai` (FastAPI) | 5 | `POST /explain` (aportes SHAP; `?top=5` para los principales) | `/api/xai/` |
| `monitoreo` (FastAPI) | 3b, 3c | `GET /series/{pais}`, `GET /carga`, `GET /metricas` | `/api/monitoreo/` |
| `ingesta` (FastAPI) | 1, 2 | `POST /datasets`, `GET /datasets`, `GET /datasets/{id}` | `/api/ingesta/` |
| `worker` | 3a + selección | Reentrena al recibir `datos.nuevos`, sube `vN` a MinIO, publica `modelo.entrenado` | – |
| `rabbitmq` | – | Middleware de mensajes (exchange `sma.eventos`) | consola `http://localhost:15672` (sma / sma) |
| `postgres` | – | Tablas `predicciones`, `datasets`, `modelos` | – |
| `minio` | – | Modelos versionados: `modelos/v1/`, `v2/`…, y `actual.txt` | consola `http://localhost:9001` (sma-admin / sma-secreto-123) |

Cada API tiene `GET /health`, métricas Prometheus en `/metrics` y documentación interactiva en `/docs`
(por ejemplo `http://localhost:8080/api/inferencia/docs`).

## Cómo levantarlo

Requisito: Docker Desktop (o Docker Engine con Compose v2). Desde la carpeta raíz del proyecto:

```bash
docker compose -f distribuido/docker-compose.yml up --build
```

- App web: http://localhost:8080
- Demo de la API: `python distribuido/cliente_demo.py` (necesita `pip install requests`)
- Demo del reentrenamiento por eventos: `python distribuido/cliente_demo.py --subir`
- Guía paso a paso para la exposición, con y sin Docker: [DEMO.md](DEMO.md)
- Sin Docker: `python distribuido/demo_sin_docker.py`

```bash
curl -X POST http://localhost:8080/api/inferencia/predict \
     -H "Content-Type: application/json" \
     -d '{"pais": "Peru", "anio": 2018}'
# {"pais":"Peru","anio":2018,"casos_estimados":31632,"nivel_alerta":"ALTO",
#  "modelo":"Extra Trees Regressor","version_modelo":"v1"}
```

Campos opcionales: `casos_anio_anterior` (si falta, se usa el último dato real del país) y
`variables`, para sobrescribir variables de programa (`hivtest`, `conf_mdr`, ...). Una variable
desconocida devuelve 422. El año va de 1980 a 2018 porque el modelo de árboles no extrapola.

## Flujo de reentrenamiento

1. `POST /api/ingesta/datasets` valida el CSV, lo registra en PostgreSQL (estado `recibido`) y publica `datos.nuevos`.
2. El `worker` lo consume (estado `entrenando`) y ejecuta `SistemaMultiagenteTB`, los 6 agentes originales.
3. Sube el resultado a MinIO como `v2`, `v3`… y solo después mueve `actual.txt` (nunca queda una versión a medias).
4. Registra las métricas de la versión en la tabla `modelos`, marca el dataset `listo` y publica `modelo.entrenado`.
5. Inferencia, XAI y Monitoreo recargan el modelo sin reiniciarse; el frontend lo toma en menos de 15 s.
6. Si el broker o el worker caen, la predicción sigue con la versión anterior. Un fallo de entrenamiento queda en el dataset con estado `error`.

## Pruebas

```bash
pip install -r distribuido/requirements-dev.txt
cd distribuido && pytest -q          # 12 pruebas, unos 25 s
pytest -q -m "not lento"             # sin el reentrenamiento completo
```

Las pruebas usan SQLite en lugar de PostgreSQL y un S3 simulado (moto) en lugar de MinIO.
Cubren predicción, validaciones, lote, aditividad de SHAP, monitoreo, métricas, ingesta, el
flujo completo de reentrenamiento y el arranque simultáneo de varios servicios. `.github/workflows/ci.yml` las corre en GitHub Actions y construye la imagen.

**Pendiente:** el `docker compose` completo (RabbitMQ, PostgreSQL, MinIO y Nginx reales) no se pudo
ejecutar en el entorno donde se preparó; conviene levantarlo una vez antes de la exposición.

## Despliegue en la nube

La misma imagen sirve para Google Cloud Run o Azure Container Apps: cada servicio es un despliegue con
su comando. RabbitMQ puede reemplazarse por CloudAMQP, PostgreSQL por Cloud SQL o Azure Database y
MinIO por Cloud Storage o S3 cambiando solo variables de entorno (`RABBIT_URL`, `DATABASE_URL`,
`S3_ENDPOINT`, `S3_BUCKET`, credenciales).

## Estructura

```
distribuido/
├── docker-compose.yml        orquestación local (10 contenedores)
├── Dockerfile                imagen común, usuario sin privilegios
├── gateway/nginx.conf        API Gateway
├── requirements-*.txt
├── DEMO.md                   guía de la demo (con y sin Docker)
├── cliente_demo.py           demo de la API a través del gateway
├── demo_sin_docker.py        demo con 3 servicios como procesos, sin Docker
├── docs/                     diagramas de arquitectura
├── tests/                    pruebas automáticas (pytest)
└── servicios/
    ├── comun/                almacén de modelos (MinIO/local), BD, eventos, esquemas
    ├── inferencia/  xai/  monitoreo/  ingesta/   APIs FastAPI
    └── worker/               reentrenamiento por eventos
```
