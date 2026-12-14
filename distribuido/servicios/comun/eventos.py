"""Mensajeria entre agentes con RabbitMQ (exchange tipo topic 'sma.eventos').

Claves de enrutamiento:
    datos.nuevos      Ingesta -> Worker de entrenamiento
    modelo.entrenado  Worker  -> Inferencia y XAI (recargan el modelo)
"""
import json
import logging
import os
import threading
import time

import pika

EXCHANGE = "sma.eventos"
RABBIT_URL = os.environ.get("RABBIT_URL", "amqp://guest:guest@rabbitmq:5672/%2F")
log = logging.getLogger("eventos")


def _conectar(intentos=30, espera=2):
    for i in range(intentos):
        try:
            con = pika.BlockingConnection(pika.URLParameters(RABBIT_URL))
            ch = con.channel()
            ch.exchange_declare(exchange=EXCHANGE, exchange_type="topic", durable=True)
            return con, ch
        except pika.exceptions.AMQPConnectionError:
            log.warning("RabbitMQ no disponible (intento %s/%s)", i + 1, intentos)
            time.sleep(espera)
    raise RuntimeError("No se pudo conectar a RabbitMQ")


def publicar(clave, mensaje):
    """Publica un evento persistente. Devuelve False si el broker no responde."""
    try:
        con, ch = _conectar(intentos=3, espera=1)
        ch.basic_publish(exchange=EXCHANGE, routing_key=clave,
                         body=json.dumps(mensaje).encode(),
                         properties=pika.BasicProperties(delivery_mode=2,
                                                         content_type="application/json"))
        con.close()
        return True
    except Exception as e:  # el servicio sigue funcionando aunque el broker caiga
        log.error("No se pudo publicar %s: %s", clave, e)
        return False


def consumir(clave, cola, manejador, exclusiva=False):
    """Bucle bloqueante: entrega cada mensaje de 'clave' a manejador(dict)."""
    while True:
        try:
            con, ch = _conectar()
            if exclusiva:
                q = ch.queue_declare(queue="", exclusive=True).method.queue
            else:
                q = ch.queue_declare(queue=cola, durable=True).method.queue
            ch.queue_bind(exchange=EXCHANGE, queue=q, routing_key=clave)
            ch.basic_qos(prefetch_count=1)

            def _cb(canal, metodo, props, cuerpo):
                try:
                    manejador(json.loads(cuerpo))
                    canal.basic_ack(metodo.delivery_tag)
                except Exception:
                    log.exception("Error procesando %s", clave)
                    canal.basic_nack(metodo.delivery_tag, requeue=False)

            ch.basic_consume(queue=q, on_message_callback=_cb)
            log.info("Escuchando %s en la cola %s", clave, q)
            ch.start_consuming()
        except Exception as e:
            log.warning("Conexion con RabbitMQ perdida (%s); reintentando", e)
            time.sleep(3)


def escuchar_en_segundo_plano(clave, manejador):
    """Para servicios web: consume en un hilo aparte con cola exclusiva."""
    t = threading.Thread(target=consumir, args=(clave, None, manejador, True), daemon=True)
    t.start()
    return t
