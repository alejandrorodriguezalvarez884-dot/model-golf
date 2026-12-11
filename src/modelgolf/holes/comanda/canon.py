"""Pedido estructurado: forma canónica compacta, JSON y comparación.

El modelo escribe la forma canónica, por ejemplo::

    3 cana|1 cafe_leche+descafeinado+leche_avena

y esta biyección fija y pública la convierte en JSON::

    {"items": [{"producto": "cafe_leche", "cantidad": 1,
                "modificadores": ["descafeinado", "leche_avena"]},
               {"producto": "cana", "cantidad": 3, "modificadores": []}]}

Gramática (estricta, sin espacios de más)::

    pedido := "" | linea ("|" linea)*
    linea  := CANTIDAD " " PRODUCTO ("+" MOD)*
    CANTIDAD := entero 1..99 sin ceros a la izquierda

El orden de las líneas y de los modificadores no importa al puntuar, y dos
líneas con el mismo producto y los mismos modificadores se suman. La cadena
vacía es un pedido vacío (el cliente lo canceló todo).
"""

from __future__ import annotations

import re
from collections import Counter

from .carta import EXCLUSIVOS, MAX_CANTIDAD, PRODUCTOS

Linea = tuple[str, tuple[str, ...]]  # (producto, modificadores ordenados)

_CANTIDAD = re.compile(r"[1-9][0-9]?")


class PedidoInvalido(ValueError):
    """La salida no es un pedido válido según la gramática y la carta."""


class Pedido:
    """Multiconjunto de líneas (producto + modificadores) con su cantidad."""

    __slots__ = ("_lineas",)

    def __init__(self) -> None:
        self._lineas: Counter[Linea] = Counter()

    def add(self, producto: str, cantidad: int = 1, mods: tuple[str, ...] | list[str] = ()) -> "Pedido":
        prod = PRODUCTOS.get(producto)
        if prod is None:
            raise PedidoInvalido(f"producto desconocido: {producto!r}")
        if isinstance(cantidad, bool) or not isinstance(cantidad, int) or cantidad < 1:
            raise PedidoInvalido(f"cantidad no válida: {cantidad!r}")
        conj = set(mods)
        if len(conj) != len(mods):
            raise PedidoInvalido(f"modificador repetido en {producto}")
        ajenos = conj - prod.mods
        if ajenos:
            raise PedidoInvalido(f"{producto} no admite {sorted(ajenos)}")
        for grupo in EXCLUSIVOS:
            if len(conj & grupo) > 1:
                raise PedidoInvalido(f"modificadores incompatibles: {sorted(conj & grupo)}")
        linea = (producto, tuple(sorted(conj)))
        total = self._lineas[linea] + cantidad
        if total > MAX_CANTIDAD:
            raise PedidoInvalido(f"cantidad total fuera de rango: {total}")
        self._lineas[linea] = total
        return self

    def lineas(self) -> list[tuple[str, int, tuple[str, ...]]]:
        """Líneas en orden canónico: (producto, cantidad, modificadores)."""
        return [(p, self._lineas[(p, m)], m) for p, m in sorted(self._lineas)]

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Pedido) and self._lineas == other._lineas

    def __hash__(self) -> int:
        return hash(frozenset(self._lineas.items()))

    def __len__(self) -> int:
        return len(self._lineas)

    def __repr__(self) -> str:
        return f"Pedido({formatea(self)!r})"


def parse(texto: str) -> Pedido:
    """Forma canónica -> Pedido. Lanza PedidoInvalido si no cumple la gramática."""
    pedido = Pedido()
    if texto == "":
        return pedido
    for trozo in texto.split("|"):
        cantidad, sep, resto = trozo.partition(" ")
        if not sep or not _CANTIDAD.fullmatch(cantidad):
            raise PedidoInvalido(f"línea mal formada: {trozo!r}")
        producto, *mods = resto.split("+")
        pedido.add(producto, int(cantidad), mods)
    return pedido


def formatea(pedido: Pedido) -> str:
    """Pedido -> forma canónica (líneas y modificadores ordenados)."""
    return "|".join(
        f"{cantidad} {'+'.join((producto, *mods))}" for producto, cantidad, mods in pedido.lineas()
    )


def a_json(pedido: Pedido) -> dict:
    return {
        "items": [
            {"producto": producto, "cantidad": cantidad, "modificadores": list(mods)}
            for producto, cantidad, mods in pedido.lineas()
        ]
    }


def desde_json(datos: dict) -> Pedido:
    pedido = Pedido()
    try:
        for item in datos["items"]:
            pedido.add(item["producto"], item["cantidad"], item.get("modificadores", ()))
    except (KeyError, TypeError) as exc:
        raise PedidoInvalido(f"JSON mal formado: {exc}") from exc
    return pedido


def acierta(prediccion: str, referencia: str) -> bool:
    """Métrica del hoyo: acierto exacto del pedido completo.

    Una predicción que no se puede interpretar cuenta como fallo.
    """
    try:
        return parse(prediccion) == parse(referencia)
    except PedidoInvalido:
        return False
