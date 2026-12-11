"""Cómo dice la gente cada cosa de la carta.

Aquí viven la jerga y los criterios léxicos del hoyo: que "un café" a secas
es un solo, que "un botellín" es un quinto o que "una cerveza" es una caña.
Lo usa el generador de datos; el runner no lo conoce.

Sintaxis de una forma: ``singular/plural[:género][!mod,mod]``. El género por
defecto es el del producto. Tras ``!`` van los modificadores con los que esa
forma no puede combinarse (p. ej. "clara con limón" y `con_casera`).

En los textos de modificador, ``@`` concuerda en género y número (o/a/os/as)
y ``%`` añade la "s" del plural. Un ``^`` inicial indica que el texto debe ir
pegado al nombre ("café con leche" + "de avena").
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Forma:
    sing: str
    plur: str
    gen: str  # "m" | "f"
    veta: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Nombre:
    """Nombre de una ración: se pide como "una de <texto>"."""

    texto: str
    gen: str
    num: str  # "s" | "p"


def _formas(gen: str, *specs: str) -> tuple[Forma, ...]:
    out = []
    for spec in specs:
        spec, _, veta = spec.partition("!")
        spec, _, g = spec.partition(":")
        sing, plur = spec.split("/")
        out.append(Forma(sing, plur, g or gen, frozenset(veta.split(",")) if veta else frozenset()))
    return tuple(out)


def _copas_de(gen: str, *bases: str) -> tuple[Forma, ...]:
    """Formas de un vino: el nombre a secas y "copa de"."""
    specs = list(bases)
    for base in bases:
        sing = base.split("/")[0]
        specs.append(f"copa de {sing}/copas de {sing}:f")
    sing = bases[0].split("/")[0]
    specs.append(f"copita de {sing}/copitas de {sing}:f")
    return _formas(gen, *specs)


# La primera forma de cada lista es la más frecuente.
FORMAS: dict[str, tuple[Forma, ...]] = {
    # --- cervezas
    "cana": _formas("f", "caña/cañas", "cañita/cañitas", "cerveza/cervezas", "birra/birras",
                    "cervecita/cervecitas"),
    "doble": _formas("m", "doble/dobles", "doble de cerveza/dobles de cerveza"),
    "tercio": _formas("m", "tercio/tercios", "mediana/medianas:f",
                      "tercio de cerveza/tercios de cerveza"),
    "quinto": _formas("m", "quinto/quintos", "botellín/botellines",
                      "botellín de cerveza/botellines de cerveza"),
    "jarra": _formas("f", "jarra/jarras", "jarra de cerveza/jarras de cerveza"),
    "clara": _formas("f", "clara/claras", "clara con limón/claras con limón!con_casera",
                     "clarita/claritas"),
    # --- vinos
    "tinto": _copas_de("m", "tinto/tintos", "vino tinto/vinos tintos"),
    "rioja": _copas_de("m", "rioja/riojas", "riojita/riojitas"),
    "ribera": _copas_de("m", "ribera/riberas", "ribera del duero/riberas del duero"),
    "blanco": _copas_de("m", "blanco/blancos", "vino blanco/vinos blancos"),
    "verdejo": _copas_de("m", "verdejo/verdejos", "verdejito/verdejitos"),
    "albarino": _copas_de("m", "albariño/albariños"),
    "rosado": _copas_de("m", "rosado/rosados", "vino rosado/vinos rosados"),
    "tinto_verano": _formas("m", "tinto de verano/tintos de verano",
                            "tinto de verano con casera/tintos de verano con casera!con_limon",
                            "tintito de verano/tintitos de verano"),
    "vermut": _formas("m", "vermut/vermuts", "vermú/vermús", "vermut de grifo/vermuts de grifo"),
    "sidra": _formas("f", "sidra/sidras", "vaso de sidra/vasos de sidra:m", "sidrina/sidrinas"),
    "mosto": _formas("m", "mosto/mostos"),
    # --- cafés e infusiones
    "cafe_solo": _formas("m", "café solo/cafés solos", "solo/solos", "café/cafés",
                         "cafelito/cafelitos", "expreso/expresos"),
    "americano": _formas("m", "americano/americanos", "café americano/cafés americanos"),
    "cortado": _formas("m", "cortado/cortados", "cortadito/cortaditos",
                       "café cortado/cafés cortados"),
    "cafe_leche": _formas("m", "café con leche/cafés con leche", "con leche/con leche",
                          "cafetito con leche/cafetitos con leche"),
    "manchado": _formas("f", "leche manchada/leches manchadas", "manchado/manchados:m",
                        "manchada/manchadas"),
    "capuchino": _formas("m", "capuchino/capuchinos", "cappuccino/cappuccinos",
                         "capuccino/capuccinos"),
    "bombon": _formas("m", "café bombón/cafés bombón", "bombón/bombones"),
    "carajillo": _formas("m", "carajillo/carajillos", "carajillo de coñac/carajillos de coñac"),
    "te": _formas("m", "té/tés", "tecito/tecitos"),
    "poleo": _formas("m", "poleo/poleos", "poleo menta/poleos menta", "menta poleo/menta poleos"),
    "manzanilla": _formas("f", "manzanilla/manzanillas",
                          "infusión de manzanilla/infusiones de manzanilla"),
    "colacao": _formas("m", "colacao/colacaos", "cola cao/cola caos", "colacaíto/colacaítos"),
    # --- refrescos
    "cola": _formas("f", "cocacola/cocacolas", "coca cola/coca colas", "coca-cola/coca-colas",
                    "coca/cocas", "cola/colas", "refresco de cola/refrescos de cola:m"),
    "naranja": _formas("f", "fanta de naranja/fantas de naranja", "fanta naranja/fantas naranja",
                       "kas de naranja/kas de naranja:m",
                       "refresco de naranja/refrescos de naranja:m"),
    "limon": _formas("f", "fanta de limón/fantas de limón", "fanta limón/fantas limón",
                     "kas limón/kas limón:m", "refresco de limón/refrescos de limón:m"),
    "tonica": _formas("f", "tónica/tónicas", "agua tónica/aguas tónicas"),
    "te_frio": _formas("m", "nestea/nesteas", "té frío/tés fríos", "té helado/tés helados"),
    "isotonica": _formas("m", "aquarius/aquarius", "acuarius/acuarius",
                         "bebida isotónica/bebidas isotónicas:f"),
    "bitter": _formas("m", "bitter kas/bitter kas", "bitter/bitters", "bíter/bíters"),
    "agua": _formas("f", "agua/aguas", "agua mineral/aguas minerales",
                    "botella de agua/botellas de agua",
                    "botellín de agua/botellines de agua:m!grande", "agua sin gas/aguas sin gas"),
    "agua_gas": _formas("f", "agua con gas/aguas con gas", "vichy/vichys:m"),
    "zumo_naranja": _formas("m", "zumo de naranja/zumos de naranja",
                            "zumito de naranja/zumitos de naranja",
                            "zumo de naranja natural/zumos de naranja naturales"),
    "zumo_pina": _formas("m", "zumo de piña/zumos de piña", "zumito de piña/zumitos de piña"),
    "zumo_melocoton": _formas("m", "zumo de melocotón/zumos de melocotón",
                              "zumito de melocotón/zumitos de melocotón"),
    # --- copas
    "gintonic": _formas("m", "gin-tonic/gin-tonics", "gintonic/gintonics", "gin tonic/gin tonics",
                        "yintonic/yintonics"),
    "ron_cola": _formas("m", "ron con cola/rones con cola", "ron cola/ron colas",
                        "cubata/cubatas", "cubata de ron/cubatas de ron",
                        "ron con cocacola/rones con cocacola"),
    "whisky_cola": _formas("m", "whisky con cola/whiskys con cola", "whisky cola/whisky colas",
                           "güisqui con cola/güisquis con cola",
                           "cubata de whisky/cubatas de whisky"),
    "whisky": _formas("m", "whisky/whiskys", "güisqui/güisquis"),
    "pacharan": _formas("m", "pacharán/pacharanes", "patxaran/patxaranes"),
    "orujo_hierbas": _formas("m", "orujo de hierbas/orujos de hierbas",
                             "licor de hierbas/licores de hierbas",
                             "chupito de hierbas/chupitos de hierbas"),
    "sol_sombra": _formas("m", "sol y sombra/sol y sombras"),
    "mojito": _formas("m", "mojito/mojitos"),
    # --- bocadillos y plancha
    "bocata_calamares": _formas("m", "bocadillo de calamares/bocadillos de calamares",
                                "bocata de calamares/bocatas de calamares",
                                "bocata calamares/bocatas calamares"),
    "bocata_jamon": _formas("m", "bocadillo de jamón/bocadillos de jamón",
                            "bocata de jamón/bocatas de jamón"),
    "bocata_lomo": _formas("m", "bocadillo de lomo/bocadillos de lomo",
                           "bocata de lomo/bocatas de lomo"),
    "bocata_tortilla": _formas("m", "bocadillo de tortilla/bocadillos de tortilla",
                               "bocata de tortilla/bocatas de tortilla"),
    "pepito": _formas("m", "pepito de ternera/pepitos de ternera", "pepito/pepitos"),
    "montado_lomo": _formas("m", "montado de lomo/montados de lomo",
                            "montadito de lomo/montaditos de lomo"),
    "sandwich_mixto": _formas("m", "sándwich mixto/sándwiches mixtos",
                              "sandwich mixto/sandwiches mixtos", "mixto/mixtos",
                              "bikini/bikinis"),
    "hamburguesa": _formas("f", "hamburguesa/hamburguesas", "burger/burgers"),
    # --- desayunos y otros
    "tostada_tomate": _formas("f", "tostada con tomate/tostadas con tomate",
                              "tostada de tomate/tostadas de tomate",
                              "tosta con tomate/tostas con tomate"),
    "tostada_mantequilla": _formas("f", "tostada con mantequilla/tostadas con mantequilla",
                                   "tostada de mantequilla/tostadas de mantequilla"),
    "croissant": _formas("m", "cruasán/cruasanes", "croissant/croissants", "curasán/curasanes"),
    "napolitana": _formas("f", "napolitana/napolitanas",
                          "napolitana de chocolate/napolitanas de chocolate"),
    "patatas_fritas": _formas("f", "bolsa de patatas/bolsas de patatas",
                              "bolsa de patatas fritas/bolsas de patatas fritas",
                              "paquete de patatas/paquetes de patatas:m"),
    "pincho_tortilla": _formas("m", "pincho de tortilla/pinchos de tortilla",
                               "pinchito de tortilla/pinchitos de tortilla",
                               "pincho de tortilla de patatas/pinchos de tortilla de patatas"),
}


def _nombres(gen: str, num: str, *textos: str) -> tuple[Nombre, ...]:
    return tuple(Nombre(t, gen, num) for t in textos)


# Productos que se piden por raciones: "una de bravas", "media de calamares".
RACIONES: dict[str, tuple[Nombre, ...]] = {
    "bravas": _nombres("f", "p", "bravas", "patatas bravas", "bravitas"),
    "patatas_alioli": _nombres("f", "p", "patatas alioli", "patatas con alioli", "patatas ali oli"),
    "croquetas": _nombres("f", "p", "croquetas", "croquetitas"),
    "calamares": _nombres("m", "p", "calamares", "calamares a la romana") + _nombres("f", "p", "rabas"),
    "chopitos": _nombres("m", "p", "chopitos") + _nombres("f", "p", "puntillitas"),
    "ensaladilla": _nombres("f", "s", "ensaladilla", "ensaladilla rusa"),
    "jamon": _nombres("m", "s", "jamón", "jamón ibérico", "jamoncito"),
    "queso": _nombres("m", "s", "queso", "queso manchego", "queso curado"),
    "boquerones": _nombres("m", "p", "boquerones", "boquerones en vinagre"),
    "pulpo": _nombres("m", "s", "pulpo", "pulpo a la gallega", "pulpo a feira"),
    "oreja": _nombres("f", "s", "oreja", "oreja a la plancha"),
    "torreznos": _nombres("m", "p", "torreznos", "torreznillos"),
    "pimientos_padron": _nombres("m", "p", "pimientos de padrón", "pimientos del padrón",
                                 "pimientos"),
    "gambas_ajillo": _nombres("f", "p", "gambas al ajillo", "gambitas al ajillo"),
    "champinones": _nombres("m", "p", "champiñones", "champiñones al ajillo", "champis"),
    "mejillones": _nombres("m", "p", "mejillones", "mejillones al vapor"),
    "aceitunas": _nombres("f", "p", "aceitunas", "olivas", "aceitunitas"),
    "churros": _nombres("m", "p", "churros", "churritos"),
}

# Nombres para "una botella de <base>".
BASES_BOTELLA: dict[str, tuple[str, ...]] = {
    "tinto": ("tinto", "vino tinto"),
    "rioja": ("rioja",),
    "ribera": ("ribera", "ribera del duero"),
    "blanco": ("blanco", "vino blanco"),
    "verdejo": ("verdejo",),
    "albarino": ("albariño",),
    "rosado": ("rosado", "vino rosado"),
    "sidra": ("sidra",),
}

# Modificadores que cambian el envase o el tamaño y no se dicen como coletilla.
MODS_ENVASE = frozenset({"botella", "media", "tapa"})

MOD_TEXTOS: dict[str, tuple[str, ...]] = {
    "sin_alcohol": ("sin alcohol", "sin alcohol", "0,0", "cero cero"),
    "sin_gluten": ("sin gluten", "para celíacos"),
    "con_casera": ("con casera", "con gaseosa"),
    "con_limon": ("con limón", "con una rodajita de limón"),
    "sin_hielo": ("sin hielo", "sin hielos"),
    "con_hielo": ("con hielo", "con hielos", "con un par de hielos"),
    "descafeinado": ("descafeinad@", "descafeinad@", "desca"),
    "sacarina": ("con sacarina", "con sacarina en vez de azúcar"),
    "para_llevar": ("para llevar", "pa llevar"),
    "leche_avena": ("con leche de avena", "con avena", "con bebida de avena"),
    "leche_soja": ("con leche de soja", "con soja"),
    "sin_lactosa": ("con leche sin lactosa", "sin lactosa"),
    "templado": ("templad@", "templadit@", "con la leche templada"),
    "zero": ("zero", "cero", "sin azúcar", "light"),
    "fria": ("frí@", "fresquit@", "de la nevera", "bien frí@"),
    "del_tiempo": ("del tiempo", "a temperatura ambiente", "no frí@"),
    "grande": ("grande%", "de litro y medio", "de las grandes"),
    "cargado": ("cargadit@", "bien cargad@", "cargad@"),
    "sin_picante": ("sin picante", "sin nada de picante", "no picante%"),
    "sin_cebolla": ("sin cebolla", "sin nada de cebolla"),
    "con_queso": ("con queso",),
    "con_huevo": ("con huevo", "con huevo frito"),
    "con_jamon": ("con jamón",),
    "con_mermelada": ("con mermelada",),
    "plancha": ("a la plancha", "pasad@ por la plancha", "hech@ a la plancha"),
    "poco_hecha": ("poco hech@", "poco pasad@"),
    "muy_hecha": ("muy hech@", "bien hech@", "muy pasad@"),
}

# Textos de modificador propios de un producto (sustituyen a los genéricos).
MOD_TEXTOS_PRODUCTO: dict[tuple[str, str], tuple[str, ...]] = {
    ("cafe_leche", "leche_avena"): ("^de avena", "con bebida de avena"),
    ("cafe_leche", "leche_soja"): ("^de soja", "con bebida de soja"),
    ("cafe_leche", "sin_lactosa"): ("^sin lactosa", "sin lactosa"),
    ("tinto_verano", "con_limon"): ("con limón", "de limón"),
    ("mojito", "sin_alcohol"): ("sin alcohol", "virgen"),
    ("tostada_tomate", "con_jamon"): ("^y jamón", "con jamón"),
    ("tostada_mantequilla", "con_mermelada"): ("^y mermelada", "con mermelada"),
}

NUMEROS = ("cero", "un", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve",
           "diez", "once", "doce")


def textos_mod(producto: str, mod: str) -> tuple[str, ...]:
    return MOD_TEXTOS_PRODUCTO.get((producto, mod), MOD_TEXTOS[mod])


def concuerda(texto: str, gen: str, plural: bool) -> str:
    """Resuelve las marcas de concordancia ``@`` y ``%``."""
    arroba = {("m", False): "o", ("f", False): "a", ("m", True): "os", ("f", True): "as"}
    return texto.replace("@", arroba[(gen, plural)]).replace("%", "s" if plural else "")
