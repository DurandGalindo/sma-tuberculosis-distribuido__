# Guía de la demo para la exposición

La demo no es obligatoria, pero suma. Hay dos formas de hacerla; prueben la que elijan
**el día anterior**, en la misma laptop que usarán para exponer.

| | Opción A: con Docker (recomendada) | Opción B: sin Docker |
|---|---|---|
| Qué se ve | Los 10 contenedores, el gateway, RabbitMQ, PostgreSQL, MinIO y el reentrenamiento en vivo | 3 servicios (Inferencia, XAI, Monitoreo) como procesos separados que responden por HTTP |
| Qué se necesita | Docker Desktop | Python 3.10 o más reciente |
| Reentrenamiento por eventos | Sí | No (necesita RabbitMQ) |
| Preparación | ~10 min la primera vez (descarga imágenes) | ~5 min (instala librerías) |

## Opción A: con Docker

1. Instalar [Docker Desktop](https://www.docker.com/products/docker-desktop/) y abrirlo.
2. Descomprimir el proyecto y abrir una terminal en su carpeta raíz.
3. Levantar todo (la primera vez tarda porque descarga imágenes y construye):
   ```bash
   docker compose -f distribuido/docker-compose.yml up --build -d
   docker compose -f distribuido/docker-compose.yml ps     # todos deben decir "running" o "healthy"
   ```
4. Instalar la librería del cliente de demo: `pip install requests`
5. El día de la exposición, con los contenedores ya levantados:

| Minuto | Qué mostrar | Cómo |
|---|---|---|
| 1 | Los contenedores corriendo | `docker compose -f distribuido/docker-compose.yml ps` |
| 2 | La app de siempre, ahora detrás del gateway | Navegador: http://localhost:8080 |
| 3 | Las APIs y sus respuestas | `python distribuido/cliente_demo.py` |
| 4 | Documentación interactiva de una API | http://localhost:8080/api/inferencia/docs → *Try it out* |
| 5 | Reentrenamiento por eventos | `python distribuido/cliente_demo.py --subir` (el modelo pasa de v1 a v2 sin reiniciar) |
| Extra | Las colas de RabbitMQ y los modelos en MinIO | http://localhost:15672 (sma / sma) · http://localhost:9001 (sma-admin / sma-secreto-123) |

Para apagar: `docker compose -f distribuido/docker-compose.yml down` (agregar `-v` borra los datos).

Si algo falla: `docker compose -f distribuido/docker-compose.yml logs <servicio>`, por ejemplo `logs worker`.

## Opción B: sin Docker

1. Abrir una terminal en la carpeta raíz del proyecto.
2. Instalar las librerías (fija scikit-learn 1.8.0, la versión con la que se entrenó el modelo):
   ```bash
   pip install -r distribuido/requirements-servicios.txt
   ```
3. Correr:
   ```bash
   python distribuido/demo_sin_docker.py
   ```
   El script levanta Inferencia (puerto 8001), XAI (8002) y Monitoreo (8003) como procesos
   independientes, hace las consultas de ejemplo e imprime los resultados. Luego deja los
   servicios encendidos para probar en vivo en http://localhost:8001/docs, :8002/docs y :8003/docs.
   Ctrl+C los detiene.

Qué decir: cada agente corre como un proceso independiente y se comunica por HTTP/REST; con
Docker Compose los mismos servicios se empaquetan en contenedores y se suman RabbitMQ,
PostgreSQL y MinIO.

## Resultado esperado (para comprobar que todo está bien)

`POST /predict` con `{"pais": "Peru", "anio": 2018}` devuelve 31 632 casos estimados, nivel de alerta ALTO, modelo v1.
