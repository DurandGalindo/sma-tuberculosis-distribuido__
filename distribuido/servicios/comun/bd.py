"""Persistencia de registros en PostgreSQL (SQLite si no hay DATABASE_URL).

Tablas: predicciones (cada consulta a /predict), datasets (cargas y su estado)
y modelos (cada version entrenada con sus metricas).
"""
import os
from datetime import datetime, timezone

from sqlalchemy import (Column, DateTime, Float, Integer, String, create_engine, select)
from sqlalchemy.orm import declarative_base, sessionmaker

Base = declarative_base()


def ahora():
    return datetime.now(timezone.utc)


class Prediccion(Base):
    __tablename__ = "predicciones"
    id = Column(Integer, primary_key=True)
    fecha = Column(DateTime(timezone=True), default=ahora)
    pais = Column(String(120), index=True)
    anio = Column(Integer)
    casos_estimados = Column(Integer)
    nivel_alerta = Column(String(10))
    version_modelo = Column(String(10))


class Dataset(Base):
    __tablename__ = "datasets"
    id = Column(Integer, primary_key=True)
    fecha = Column(DateTime(timezone=True), default=ahora)
    archivo = Column(String(200))
    estado = Column(String(20), default="recibido")   # recibido | entrenando | listo | error
    version_resultante = Column(String(10), nullable=True)
    detalle = Column(String(500), nullable=True)


class Modelo(Base):
    __tablename__ = "modelos"
    version = Column(String(10), primary_key=True)
    fecha = Column(DateTime(timezone=True), default=ahora)
    nombre = Column(String(60))
    r2 = Column(Float)
    rmse = Column(Float)
    mae = Column(Float)


_motor = None
_Sesion = None


def sesion():
    global _motor, _Sesion
    if _Sesion is None:
        url = os.environ.get("DATABASE_URL", "sqlite:////tmp/sma-tb.db")
        _motor = create_engine(url, pool_pre_ping=True, future=True)
        Base.metadata.create_all(_motor)
        _Sesion = sessionmaker(bind=_motor, expire_on_commit=False, future=True)
    return _Sesion()


def reiniciar():
    """Solo para pruebas."""
    global _motor, _Sesion
    _motor, _Sesion = None, None


def a_dict(obj):
    return {c.name: (getattr(obj, c.name).isoformat() if isinstance(getattr(obj, c.name), datetime)
                     else getattr(obj, c.name)) for c in obj.__table__.columns}


def guardar(obj):
    with sesion() as s:
        s.add(obj)
        s.commit()
        return obj


def ultimos(modelo, limite=20, **filtros):
    with sesion() as s:
        q = select(modelo)
        for k, v in filtros.items():
            q = q.where(getattr(modelo, k) == v)
        orden = modelo.fecha.desc()
        return [a_dict(o) for o in s.scalars(q.order_by(orden).limit(limite))]


def actualizar_dataset(id_, **campos):
    with sesion() as s:
        d = s.get(Dataset, id_)
        if d:
            for k, v in campos.items():
                setattr(d, k, v)
            s.commit()
