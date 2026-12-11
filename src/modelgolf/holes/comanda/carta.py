"""La carta del bar: el espacio de salida del hoyo 1.

Es normativa y pública. Define qué productos existen, qué modificadores admite
cada uno y cuáles son incompatibles entre sí. Cómo dice la gente cada cosa
(jerga, erratas) NO está aquí: eso es cosa del generador de datos.
"""

from __future__ import annotations

from dataclasses import dataclass

CARTA_VERSION = 1

# Cantidad máxima por línea de pedido tras fusionar líneas iguales.
MAX_CANTIDAD = 99


@dataclass(frozen=True)
class Producto:
    id: str
    nombre: str
    categoria: str
    mods: frozenset[str]


# Descripción de cada modificador (vocabulario cerrado).
MODS: dict[str, str] = {
    "sin_alcohol": "sin alcohol",
    "sin_gluten": "sin gluten",
    "con_casera": "con gaseosa en vez de limón",
    "con_limon": "con limón",
    "botella": "la botella entera, no la copa",
    "sin_hielo": "sin hielo",
    "con_hielo": "con hielo",
    "descafeinado": "descafeinado",
    "sacarina": "con sacarina",
    "para_llevar": "para llevar",
    "leche_avena": "con leche de avena",
    "leche_soja": "con leche de soja",
    "sin_lactosa": "con leche sin lactosa",
    "templado": "con la leche templada",
    "zero": "sin azúcar",
    "fria": "fría",
    "del_tiempo": "del tiempo",
    "grande": "botella grande",
    "cargado": "cargadito",
    "media": "media ración / medio bocadillo / media tostada",
    "tapa": "tamaño tapa",
    "sin_picante": "sin picante",
    "sin_cebolla": "sin cebolla",
    "con_queso": "con queso",
    "con_huevo": "con huevo",
    "con_jamon": "con jamón",
    "con_mermelada": "con mermelada",
    "plancha": "a la plancha",
    "poco_hecha": "poco hecha",
    "muy_hecha": "muy hecha",
}

# Modificadores que no pueden ir juntos en la misma línea.
EXCLUSIVOS: tuple[frozenset[str], ...] = (
    frozenset({"media", "tapa"}),
    frozenset({"leche_avena", "leche_soja", "sin_lactosa"}),
    frozenset({"fria", "del_tiempo"}),
    frozenset({"poco_hecha", "muy_hecha"}),
    frozenset({"con_limon", "con_casera"}),
    frozenset({"con_hielo", "sin_hielo"}),
)

_CERVEZA = "sin_alcohol sin_gluten"
_VINO = "botella"
_CAFE = "descafeinado con_hielo sacarina para_llevar"
_LECHE = "leche_avena leche_soja sin_lactosa templado"
_INFUSION = "con_hielo sacarina para_llevar"
_REFRESCO = "sin_hielo con_limon"
_COPA = "sin_hielo cargado"
_LICOR = "con_hielo"
_RACION = "media tapa"
_BOCATA = "media para_llevar"

# (id, nombre, categoría, modificadores admitidos)
_FILAS: tuple[tuple[str, str, str, str], ...] = (
    # --- cervezas
    ("cana", "Caña", "cerveza", _CERVEZA),
    ("doble", "Doble", "cerveza", _CERVEZA),
    ("tercio", "Tercio", "cerveza", _CERVEZA),
    ("quinto", "Quinto / botellín", "cerveza", _CERVEZA),
    ("jarra", "Jarra", "cerveza", _CERVEZA),
    ("clara", "Clara", "cerveza", _CERVEZA + " con_casera"),
    # --- vinos y similares
    ("tinto", "Tinto de la casa", "vino", _VINO),
    ("rioja", "Rioja", "vino", _VINO),
    ("ribera", "Ribera", "vino", _VINO),
    ("blanco", "Blanco de la casa", "vino", _VINO),
    ("verdejo", "Verdejo", "vino", _VINO),
    ("albarino", "Albariño", "vino", _VINO),
    ("rosado", "Rosado", "vino", _VINO),
    ("tinto_verano", "Tinto de verano", "vino", "con_limon sin_hielo"),
    ("vermut", "Vermut", "vino", "sin_hielo"),
    ("sidra", "Sidra", "vino", _VINO),
    ("mosto", "Mosto", "vino", "sin_hielo"),
    # --- cafés e infusiones
    ("cafe_solo", "Café solo", "cafe", _CAFE),
    ("americano", "Americano", "cafe", _CAFE),
    ("cortado", "Cortado", "cafe", f"{_CAFE} {_LECHE}"),
    ("cafe_leche", "Café con leche", "cafe", f"{_CAFE} {_LECHE}"),
    ("manchado", "Leche manchada", "cafe", f"{_CAFE} {_LECHE}"),
    ("capuchino", "Capuchino", "cafe", f"{_CAFE} {_LECHE}"),
    ("bombon", "Café bombón", "cafe", "descafeinado para_llevar"),
    ("carajillo", "Carajillo", "cafe", "descafeinado"),
    ("te", "Té", "cafe", _INFUSION),
    ("poleo", "Poleo menta", "cafe", _INFUSION),
    ("manzanilla", "Manzanilla", "cafe", _INFUSION),
    ("colacao", "Colacao", "cafe", f"{_LECHE} para_llevar"),
    # --- refrescos
    ("cola", "Refresco de cola", "refresco", f"{_REFRESCO} zero"),
    ("naranja", "Refresco de naranja", "refresco", "sin_hielo zero"),
    ("limon", "Refresco de limón", "refresco", "sin_hielo zero"),
    ("tonica", "Tónica", "refresco", _REFRESCO),
    ("te_frio", "Té frío", "refresco", "sin_hielo"),
    ("isotonica", "Bebida isotónica", "refresco", "sin_hielo"),
    ("bitter", "Bitter sin alcohol", "refresco", "sin_hielo"),
    ("agua", "Agua", "refresco", "fria del_tiempo grande"),
    ("agua_gas", "Agua con gas", "refresco", "con_limon sin_hielo"),
    ("zumo_naranja", "Zumo de naranja", "refresco", "sin_hielo"),
    ("zumo_pina", "Zumo de piña", "refresco", "sin_hielo"),
    ("zumo_melocoton", "Zumo de melocotón", "refresco", "sin_hielo"),
    # --- copas y licores
    ("gintonic", "Gin-tonic", "copa", _COPA),
    ("ron_cola", "Ron con cola", "copa", f"{_COPA} zero"),
    ("whisky_cola", "Whisky con cola", "copa", f"{_COPA} zero"),
    ("whisky", "Whisky", "copa", _LICOR),
    ("pacharan", "Pacharán", "copa", _LICOR),
    ("orujo_hierbas", "Orujo de hierbas", "copa", _LICOR),
    ("sol_sombra", "Sol y sombra", "copa", ""),
    ("mojito", "Mojito", "copa", "sin_alcohol"),
    # --- raciones
    ("bravas", "Patatas bravas", "racion", f"{_RACION} sin_picante"),
    ("patatas_alioli", "Patatas alioli", "racion", _RACION),
    ("croquetas", "Croquetas", "racion", _RACION),
    ("calamares", "Calamares", "racion", _RACION),
    ("chopitos", "Chopitos", "racion", _RACION),
    ("ensaladilla", "Ensaladilla rusa", "racion", _RACION),
    ("jamon", "Jamón", "racion", _RACION),
    ("queso", "Queso", "racion", _RACION),
    ("boquerones", "Boquerones en vinagre", "racion", _RACION),
    ("pulpo", "Pulpo a la gallega", "racion", f"{_RACION} sin_picante"),
    ("oreja", "Oreja a la plancha", "racion", f"{_RACION} sin_picante"),
    ("torreznos", "Torreznos", "racion", _RACION),
    ("pimientos_padron", "Pimientos de Padrón", "racion", _RACION),
    ("gambas_ajillo", "Gambas al ajillo", "racion", f"{_RACION} sin_picante"),
    ("champinones", "Champiñones al ajillo", "racion", _RACION),
    ("mejillones", "Mejillones", "racion", _RACION),
    ("aceitunas", "Aceitunas", "racion", ""),
    ("patatas_fritas", "Patatas fritas de bolsa", "racion", ""),
    ("pincho_tortilla", "Pincho de tortilla", "racion", "sin_cebolla"),
    # --- bocadillos y plancha
    ("bocata_calamares", "Bocadillo de calamares", "bocadillo", _BOCATA),
    ("bocata_jamon", "Bocadillo de jamón", "bocadillo", _BOCATA),
    ("bocata_lomo", "Bocadillo de lomo", "bocadillo", f"{_BOCATA} con_queso"),
    ("bocata_tortilla", "Bocadillo de tortilla", "bocadillo", f"{_BOCATA} sin_cebolla"),
    ("pepito", "Pepito de ternera", "bocadillo", f"{_BOCATA} con_queso"),
    ("montado_lomo", "Montado de lomo", "bocadillo", "con_queso"),
    ("sandwich_mixto", "Sándwich mixto", "bocadillo", "con_huevo para_llevar"),
    ("hamburguesa", "Hamburguesa", "bocadillo",
     "sin_cebolla con_queso poco_hecha muy_hecha para_llevar"),
    # --- desayunos
    ("tostada_tomate", "Tostada con tomate", "desayuno", "media con_jamon sin_gluten"),
    ("tostada_mantequilla", "Tostada con mantequilla", "desayuno",
     "media con_mermelada sin_gluten"),
    ("croissant", "Cruasán", "desayuno", "plancha para_llevar"),
    ("napolitana", "Napolitana de chocolate", "desayuno", "para_llevar"),
    ("churros", "Ración de churros", "desayuno", "media"),
)

PRODUCTOS: dict[str, Producto] = {
    pid: Producto(pid, nombre, cat, frozenset(mods.split()))
    for pid, nombre, cat, mods in _FILAS
}

CATEGORIAS: tuple[str, ...] = tuple(dict.fromkeys(p.categoria for p in PRODUCTOS.values()))


def carta_dict() -> dict:
    """La carta como diccionario serializable (para la web y para participantes)."""
    return {
        "version": CARTA_VERSION,
        "max_cantidad": MAX_CANTIDAD,
        "mods": dict(MODS),
        "exclusivos": [sorted(g) for g in EXCLUSIVOS],
        "productos": [
            {"id": p.id, "nombre": p.nombre, "categoria": p.categoria, "mods": sorted(p.mods)}
            for p in PRODUCTOS.values()
        ],
    }
