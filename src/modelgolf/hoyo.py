"""Definición de un hoyo: límites, umbral y métrica."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Hoyo:
    id: str
    titulo: str
    tope_bytes: int  # tamaño máximo del model.onnx
    umbral: float  # acierto mínimo para entrar en el ranking
    max_bytes_entrada: int
    max_bytes_salida: int
    segundos_total: float  # para todo el test, en la máquina de referencia
    segundos_ejemplo: float
    memoria_bytes: int
    acierta: Callable[[str, str], bool]  # (predicción, referencia) -> acierto


def hoyo(hoyo_id: str) -> Hoyo:
    if hoyo_id == "comanda":
        from .holes.comanda import HOYO

        return HOYO
    raise KeyError(f"hoyo desconocido: {hoyo_id!r}")
