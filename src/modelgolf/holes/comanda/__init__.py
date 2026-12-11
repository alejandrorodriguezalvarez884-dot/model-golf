"""Hoyo 1: comanda de bar en castellano coloquial -> pedido estructurado."""

from modelgolf.hoyo import Hoyo

from .canon import acierta

HOLE_ID = "comanda"

HOYO = Hoyo(
    id=HOLE_ID,
    titulo="La comanda",
    tope_bytes=1_048_576,
    umbral=0.80,
    max_bytes_entrada=256,
    max_bytes_salida=128,
    segundos_total=600.0,  # provisional
    segundos_ejemplo=5.0,
    memoria_bytes=512 * 1024 * 1024,
    acierta=acierta,
)
