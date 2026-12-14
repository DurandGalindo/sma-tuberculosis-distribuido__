from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class Entrada(BaseModel):
    pais: str = Field(..., examples=["Peru"])
    anio: int = Field(..., ge=1980, le=2018, description="El modelo no extrapola fuera de 1980-2018")
    casos_anio_anterior: Optional[float] = Field(None, description="c_newinc_lag1; si falta, se usa el ultimo dato real del pais")
    variables: Dict[str, float] = Field(default_factory=dict, description="Variables de programa a sobrescribir (hivtest, conf_mdr, ...)")


class Lote(BaseModel):
    """Varias consultas en una sola llamada (p. ej. todos los paises de una region)."""
    consultas: List[Entrada] = Field(..., min_length=1, max_length=500)
