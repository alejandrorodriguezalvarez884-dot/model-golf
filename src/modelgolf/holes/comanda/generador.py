"""Generador de comandas: texto coloquial + pedido final de referencia.

Cada comanda se construye como una pequeña historia: el cliente pide unas
cosas, a veces se corrige sobre la marcha ("dos cañas, no, mejor tres"), a
veces vuelve atrás al final ("ah, y quita las bravas") y a veces lo cancela
todo. El pedido de referencia es el estado final.

Cambiar cualquier cosa de este módulo, del léxico o del ruido cambia los
datos generados: hay que subir GENERADOR_VERSION.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from modelgolf.rng import Rng

from .canon import Pedido, formatea
from .carta import EXCLUSIVOS, PRODUCTOS
from .lexico import (
    BASES_BOTELLA,
    FORMAS,
    MODS_ENVASE,
    NUMEROS,
    RACIONES,
    concuerda,
    textos_mod,
)
from .ruido import aplica_ruido

GENERADOR_VERSION = 1

MAX_BYTES_ENTRADA = 256
MAX_BYTES_SALIDA = 120

_BEBIDAS = frozenset({"cerveza", "vino", "cafe", "refresco", "copa"})
_COMIDA = frozenset({"racion", "bocadillo", "desayuno"})

_MOMENTOS: tuple[dict[str, float], ...] = (
    {"cafe": 5, "desayuno": 4, "refresco": 1, "bocadillo": 0.5},  # desayuno
    {"cerveza": 5, "vino": 3, "refresco": 2, "racion": 4, "copa": 0.3},  # cañas
    {"racion": 5, "bocadillo": 3, "cerveza": 2, "vino": 2, "refresco": 2, "cafe": 1},  # comida
    {"copa": 5, "refresco": 2, "cerveza": 1, "cafe": 0.5},  # copas
    {"cerveza": 1, "vino": 1, "cafe": 1, "refresco": 1, "copa": 1, "racion": 1,
     "bocadillo": 1, "desayuno": 1},  # de todo
)

_CANT_BEBIDA = ((1, 50), (2, 25), (3, 10), (4, 6), (5, 3), (6, 3), (7, 1), (8, 1), (10, 0.5),
                (12, 0.5))
_CANT_COMIDA = ((1, 62), (2, 25), (3, 8), (4, 3), (5, 1), (6, 1))

_APERTURAS: tuple[tuple[str, str], ...] = (
    ("", ""), ("", ""), ("", ""),
    ("ponme ", ""), ("ponme ", ""), ("me pones ", ""), ("nos pones ", ""), ("ponnos ", ""),
    ("cuando puedas ", ""), ("cuando puedas nos pones ", ""), ("hola, buenas, queríamos ", ""),
    ("¿me pones ", "?"), ("¿nos puedes poner ", "?"), ("hola, ¿me pones ", "?"),
    ("a ver, apunta: ", ""), ("jefe, ", ""), ("perdona, ", ""), ("mira, va a ser ", ""),
    ("pues ", ""), ("queríamos ", ""), ("para mí ", ""), ("yo quiero ", ""),
    ("vamos a querer ", ""), ("tráenos ", ""), ("oye, ponme ", ""),
    ("buenas tardes, queríamos ", ""), ("buenos días, me pones ", ""),
    ("una cosa, ponme ", ""), ("a ver, ", ""), ("venga, pues ", ""), ("buenas, ", ""),
    ("te pido: ", ""), ("apunta, ", ""), ("nos vas a poner ", ""), ("me vas a poner ", ""),
)

_CHARLA_PREVIA = (
    "somos {n}. ", "para la mesa {n}. ", "estamos en la terraza, mesa {n}. ",
    "qué calor hace hoy. ", "llevamos un rato esperando. ", "perdona, que tenemos prisa. ",
    "venimos {n}. ", "es para la mesa del fondo. ", "hola, somos los de la mesa {n}. ",
)

_CIERRES = (
    ", por favor", " por favor", ", porfa", ", gracias", ", cuando puedas", " y ya está",
    " y nada más", ", eso es todo", ", nada más, gracias", " y la cuenta cuando puedas",
    ", que tenemos prisa", ", para la mesa {n}", " y nos cobras", ", muchas gracias",
    ", si puede ser", ", no, nada más", ", y ya",
)

_CIERRES_NEGATIVOS = (" y nada más", ", nada más, gracias", ", no, nada más")

_PREFIJOS_TARDE = ("", "", "ah, ", "perdona, ", "espera, ", "oye, ", "ay, ", "bueno, ",
                   "una cosa, ", "por cierto, ")

_CANCELA = (
    "mira, déjalo, no pongas nada", "bah, olvídalo, no queremos nada",
    "perdona, cancela todo, que nos tenemos que ir", "nada, nada, déjalo, que nos vamos",
    "anula todo", "mejor no pongas nada, que nos vamos",
)

_REINICIA = (
    "mira, olvida todo eso. ponme solo {np}", "bah, borra todo. mejor solo {np}",
    "espera, cancela todo lo anterior, solo {np}", "no, déjalo, quita todo y ponme {np}",
    "a ver, empiezo de nuevo: {np}",
)

_ARTICULO = {("m", "s"): "el", ("f", "s"): "la", ("m", "p"): "los", ("f", "p"): "las"}


@dataclass
class Item:
    prod: str
    qty: int
    mods: frozenset[str]
    split: tuple[int, str] | None = None  # (k, mod): k unidades llevan además ese mod
    vivo: bool = True
    kind: str = ""  # norm | rac | bot
    sing: str = ""
    plur: str = ""
    gen: str = "f"
    num: str = "s"  # número propio del nombre (solo raciones)
    veta: frozenset[str] = frozenset()
    texto: str = ""  # todo lo que se ha dicho de este item

    @property
    def categoria(self) -> str:
        return PRODUCTOS[self.prod].categoria


@dataclass(frozen=True)
class Ejemplo:
    texto: str
    objetivo: str  # forma canónica: líneas en orden alfabético
    tags: tuple[str, ...] = field(default=())
    en_orden: str = ""  # el mismo pedido con las líneas en el orden en que se piden


def _compatibles(mods: frozenset[str] | set[str]) -> bool:
    return all(len(mods & g) <= 1 for g in EXCLUSIVOS)


class _Comanda:
    def __init__(self, rng: Rng) -> None:
        self.rng = rng
        self.digitos = rng.chance(0.2)
        self.pesos = rng.choice(_MOMENTOS)
        self.items: list[Item] = []  # todos los mencionados, vivos o no
        self.orden: list[Item] = []  # los que cuentan, en orden
        self.usados: set[str] = set()
        self.tags: set[str] = set()

    # ------------------------------------------------------------ números

    def numero(self, q: int, gen: str, pron: bool = False) -> str:
        if q == 1:
            if self.digitos and self.rng.chance(0.3):
                return "1"
            if gen == "f":
                return "una"
            return "uno" if pron else "un"
        if self.digitos or q >= len(NUMEROS):
            return str(q)
        return NUMEROS[q]

    def numero_suelto(self) -> str:
        n = self.rng.between(2, 20)
        return str(n) if self.digitos or n >= len(NUMEROS) else NUMEROS[n]

    # ------------------------------------------------------------ items

    def nuevo(self) -> Item:
        rng = self.rng
        libres = {c: [p for p in PRODUCTOS.values() if p.categoria == c and p.id not in self.usados]
                  for c in self.pesos}
        cat = rng.weighted([(c, w) for c, w in self.pesos.items() if libres[c]])
        prod = rng.choice(libres[cat])
        qty = rng.weighted(_CANT_COMIDA if cat in _COMIDA else _CANT_BEBIDA)

        cuantos = rng.weighted(((0, 58), (1, 30), (2, 10), (3, 2)))
        mods: set[str] = set()
        for m in rng.shuffled(sorted(prod.mods)):
            if len(mods) >= cuantos:
                break
            if _compatibles(mods | {m}):
                mods.add(m)

        it = Item(prod.id, qty, frozenset(mods))
        self._nombra(it)
        self._quiza_reparte(it)
        self.usados.add(prod.id)
        self.items.append(it)
        return it

    def _nombra(self, it: Item) -> None:
        rng = self.rng
        if it.prod in RACIONES:
            nombres = RACIONES[it.prod]
            n = rng.weighted([(n, 3 if i == 0 else 1) for i, n in enumerate(nombres)])
            it.kind, it.sing, it.plur, it.gen, it.num = "rac", n.texto, n.texto, n.gen, n.num
        elif "botella" in it.mods:
            base = rng.choice(BASES_BOTELLA[it.prod])
            it.kind, it.gen = "bot", "f"
            it.sing, it.plur = f"botella de {base}", f"botellas de {base}"
        else:
            formas = [f for f in FORMAS[it.prod] if not f.veta & it.mods]
            f = rng.weighted([(f, 3 if i == 0 else 1) for i, f in enumerate(formas)])
            it.kind, it.sing, it.plur, it.gen, it.veta = "norm", f.sing, f.plur, f.gen, f.veta

    def _mods_anadibles(self, it: Item) -> list[str]:
        """Modificadores que se le pueden añadir de palabra a un item ya dicho."""
        if it.kind == "bot":
            return []
        return [
            m for m in sorted(PRODUCTOS[it.prod].mods - it.mods - MODS_ENVASE - it.veta)
            if _compatibles(it.mods | {m})
            and any(not t.startswith("^") for t in textos_mod(it.prod, m))
        ]

    def _quiza_reparte(self, it: Item) -> None:
        if it.kind != "norm" or it.qty < 2 or "media" in it.mods or not self.rng.chance(0.12):
            return
        candidatos = self._mods_anadibles(it)
        if not candidatos:
            return
        k = 1 if self.rng.chance(0.7) else self.rng.between(1, it.qty - 1)
        it.split = (k, self.rng.choice(candidatos))
        self.tags.add("reparto")

    # ------------------------------------------------------------ texto

    def _texto_mod(self, it: Item, mod: str, plural: bool, pegado: bool = True) -> str:
        opciones = [t for t in textos_mod(it.prod, mod) if pegado or not t.startswith("^")]
        return concuerda(self.rng.choice(opciones), it.gen, plural)

    def _coletillas(self, it: Item, plural: bool) -> str:
        textos = [self._texto_mod(it, m, plural) for m in self.rng.shuffled(sorted(it.mods - MODS_ENVASE))]
        pegados = [t[1:] for t in textos if t.startswith("^")]
        resto = [t for t in textos if not t.startswith("^")]
        return "".join(" " + t for t in pegados + resto)

    def np(self, it: Item, llano: bool = False) -> str:
        """Sintagma completo del item: cantidad + nombre + modificadores."""
        rng, q = self.rng, it.qty
        if it.kind == "rac":
            n, w = it.sing, self.numero(q, "f")
            plural = it.num == "p"
            if "media" in it.mods:
                opciones = ([f"media de {n}", f"media ración de {n}"] if q == 1
                            else [f"{w} medias de {n}", f"{w} medias raciones de {n}"])
            elif "tapa" in it.mods:
                opciones = ([f"{w} tapa de {n}", f"{w} tapita de {n}"] if q == 1
                            else [f"{w} tapas de {n}", f"{w} tapitas de {n}"])
            elif q == 1:
                opciones = [f"{w} de {n}", f"{w} de {n}", f"{w} ración de {n}"]
                if plural and w != "1":
                    opciones.append(f"{'unas' if it.gen == 'f' else 'unos'} {n}")
            else:
                opciones = [f"{w} de {n}", f"{w} de {n}", f"{w} raciones de {n}"]
                if q == 2 and not self.digitos:
                    opciones.append(f"un par de raciones de {n}")
            texto = rng.choice(opciones) + self._coletillas(it, plural)
        else:
            cabeza = it.sing if q == 1 else it.plur
            if "media" in it.mods and it.kind == "norm":
                medio = {("m", False): "medio", ("f", False): "media",
                         ("m", True): "medios", ("f", True): "medias"}[(it.gen, q > 1)]
                cabeza = f"{medio} {cabeza}"
            w = self.numero(q, it.gen)
            if q == 1 and w == "una" and it.sing.startswith("agua") and rng.chance(0.5):
                w = "un"
            if not llano and not self.digitos:
                if q == 2 and rng.chance(0.15):
                    w = "un par de"
                elif q == 6 and it.categoria in _BEBIDAS and rng.chance(0.2):
                    w = "media docena de"
            texto = f"{w} {cabeza}" + self._coletillas(it, q > 1)
            if it.split:
                k, mod = it.split
                wk = self.numero(k, it.gen, pron=True)
                mt = self._texto_mod(it, mod, k > 1, pegado=False)
                ellos = "ellos" if it.gen == "m" else "ellas"
                sea = "sean" if k > 1 else "sea"
                texto += rng.choice([f", {wk} {mt}", f", {wk} {mt}", f", {wk} de {ellos} {mt}",
                                     f", {wk} que {sea} {mt}"])
        it.texto = f"{it.texto} {texto}".strip()
        return texto

    def definido(self, it: Item) -> str:
        """Referencia a un item ya mencionado: "las cañas", "el pulpo"."""
        if it.kind == "rac":
            return f"{_ARTICULO[(it.gen, it.num)]} {it.sing}"
        if it.qty == 1:
            art = "el" if it.gen == "m" or it.sing.startswith("agua") else "la"
            return f"{art} {it.sing}"
        return f"{_ARTICULO[(it.gen, 'p')]} {it.plur}"

    def cuenta(self, it: Item, q: int) -> str:
        """Cantidad + nombre a secas: "tres cañas", "dos de bravas"."""
        if it.kind == "rac":
            return f"{self.numero(q, 'f')} de {it.sing}"
        return f"{self.numero(q, it.gen)} {it.sing if q == 1 else it.plur}"

    def referible(self, it: Item) -> bool:
        """¿Se puede nombrar este item sin que se confunda con otro?"""
        propias = {it.sing, it.plur}
        for otro in self.items:
            if otro is it:
                continue
            if any(f" {p} " in f" {otro.texto} " for p in propias):
                return False
            if any(f" {o} " in f" {p} " for o in (otro.sing, otro.plur) for p in propias):
                return False
        return True

    def _otra_cantidad(self, it: Item) -> int:
        while True:
            q = self.rng.between(1, 6)
            if q != it.qty:
                return q

    # ------------------------------------------------------------ correcciones al vuelo

    def segmento(self, it: Item) -> tuple[str, Item | None]:
        """Texto de un item con su posible corrección inmediata.

        Devuelve el texto y el item que queda en el pedido (None si se retira).
        """
        rng = self.rng
        r = rng.random()
        sin_tamano = not it.mods & {"media", "tapa"}
        gen = "f" if it.kind == "rac" else it.gen

        if it.split is None and r < 0.03 and it.kind != "rac" and sin_tamano:
            # "dos, digo tres cañas"
            mala = self.numero(self._otra_cantidad(it), gen, pron=True)
            np = self.np(it, llano=True)
            self.tags.add("cantidad_al_vuelo")
            return rng.choice([f"{mala}, digo {np}", f"{mala}... no, {np}", f"{mala}, perdón, {np}",
                               f"{mala} no, {np}"]), it

        np = self.np(it)
        if it.split is not None:
            return np, it

        if r < 0.08 and sin_tamano:
            it.qty = self._otra_cantidad(it)
            w = self.numero(it.qty, gen, pron=True)
            self.tags.add("cantidad_al_vuelo")
            opciones = [f", no, {w}", f", bueno, mejor {w}", f"... digo {w}", f", no espera, {w}",
                        f", perdón, {w}"]
            if it.qty > 1:
                opciones.append(f", que sean {w}")
            return np + rng.choice(opciones), it

        if r < 0.12:
            it.vivo = False
            nuevo = self.nuevo()
            self.tags.add("cambio_al_vuelo")
            np2 = self.np(nuevo)
            return np + rng.choice([f", no, mejor {np2}", f", bueno no, {np2}", f", o mejor {np2}",
                                    f", espera, mejor {np2}", f", no no, {np2}"]), nuevo

        if r < 0.145:
            it.vivo = False
            self.tags.add("retirada_al_vuelo")
            opciones = [", ay no, eso no", ", bueno no, eso último no", ", no, eso mejor no"]
            if self.referible(it):
                ref = self.definido(it)
                opciones += [f", no, {ref} no", f", bueno, {ref} mejor no", f", no, quita {ref}"]
            return np + rng.choice(opciones), None

        return np, it

    # ------------------------------------------------------------ correcciones tardías

    def tardia(self) -> str | None:
        """Una frase posterior que modifica el pedido. None si no se pudo."""
        rng = self.rng
        tipo = rng.weighted((("cantidad", 25), ("cambio", 15), ("retirada", 20), ("mod", 15),
                             ("otra", 10), ("anadido", 15)))
        if tipo == "anadido":
            it = self.nuevo()
            self.orden.append(it)
            np = self.np(it)
            self.tags.add("anadido_tardio")
            return rng.choice([f"y también {np}", f"ah, y {np}", f"se me olvidaba, {np}",
                               f"añade {np}", f"y {np}", f"y ponme también {np}"])

        candidatos = [it for it in self.orden if self.referible(it)]
        if tipo != "retirada":
            candidatos = [it for it in candidatos if it.split is None]
        if not candidatos:
            return None
        it = rng.choice(candidatos)
        ref = self.definido(it)
        prefijo = rng.choice(_PREFIJOS_TARDE)
        sin_tamano = not it.mods & {"media", "tapa"}

        if tipo == "cantidad":
            vieja = it.qty
            it.qty = self._otra_cantidad(it)
            gen = "f" if it.kind == "rac" else it.gen
            w = self.numero(it.qty, gen, pron=True)
            opciones = [f"mejor {self.np(it)}", f"al final {self.np(it)}"]
            if sin_tamano:
                opciones.append(f"{ref} que sean {w}" if it.qty > 1 else f"{ref} que sea solo {w}")
                opciones.append(f"{ref} mejor {w}")
            if not it.mods:
                opciones.append(f"{self.cuenta(it, it.qty)}, no {self.numero(vieja, gen, pron=True)}")
                if it.kind != "rac":
                    opciones.append(f"de {it.plur} pon {w}")
            self.tags.add("cantidad_tardia")
            return prefijo + rng.choice(opciones)

        if tipo == "cambio":
            it.vivo = False
            nuevo = self.nuevo()
            self.orden[self.orden.index(it)] = nuevo
            np = self.np(nuevo)
            self.tags.add("cambio_tardio")
            return prefijo + rng.choice([f"cambia {ref} por {np}", f"en vez de {ref} ponme {np}",
                                         f"{ref} no, mejor {np}", f"quita {ref} y pon {np}"])

        if tipo == "retirada":
            it.vivo = False
            self.orden.remove(it)
            self.tags.add("retirada_tardia")
            return prefijo + rng.choice([f"quita {ref}", f"{ref} mejor no", f"{ref} al final no",
                                         f"sin {ref}", f"borra {ref}", f"olvida {ref}",
                                         f"{ref} no hace falta"])

        if tipo == "mod":
            posibles = self._mods_anadibles(it)
            if not posibles:
                return None
            mod = rng.choice(posibles)
            plural = it.num == "p" if it.kind == "rac" else it.qty > 1
            mt = self._texto_mod(it, mod, plural, pegado=False)
            it.mods = it.mods | {mod}
            it.texto += f" {mt}"
            sea = "sean" if plural else "sea"
            self.tags.add("mod_tardio")
            return prefijo + rng.choice([f"{ref} que {sea} {mt}", f"{ref}, {mt}",
                                         f"{ref} mejor {mt}", f"{ref} {mt}"])

        # "otra": una (o varias) más de algo sin modificadores
        if it.mods:
            return None
        mas = 1 if rng.chance(0.8) else rng.between(2, 3)
        it.qty += mas
        self.tags.add("otra_mas")
        if mas > 1:
            return f"y {self.cuenta(it, mas)} más"
        if it.kind == "rac":
            return rng.choice([f"y otra de {it.sing}", f"pon otra de {it.sing}",
                               f"y otra ración de {it.sing}", f"otra de {it.sing} más"])
        otro = "otro" if it.gen == "m" else "otra"
        return rng.choice([f"y {otro} {it.sing} más", f"pon {otro} {it.sing}", f"y {otro} {it.sing}",
                           f"{otro} {it.sing} más"])

    # ------------------------------------------------------------ montaje

    def _conector(self, previo: Item | None, it: Item, ultimo: bool) -> str:
        opciones: list[tuple[str, float]]
        if ultimo:
            opciones = [(" y ", 5), (", y ", 1), (", ", 2), (" y también ", 0.5),
                        (", y luego ", 0.5), (" más ", 0.3)]
        else:
            opciones = [(", ", 6), (" y ", 1), (", luego ", 0.3), (", también ", 0.3)]
        if it.categoria == "racion":
            opciones += [(", y para picar ", 0.6), (", y de comer ", 0.3)]
        if it.categoria in _BEBIDAS and previo is not None and previo.categoria in _COMIDA:
            opciones += [(", y de beber ", 0.8), (", para beber ", 0.3)]
        opciones += [(", para mí ", 0.15), (", para él ", 0.1), (", para ella ", 0.1),
                     (", y para la niña ", 0.1), (", para el niño ", 0.1),
                     (", eh, ", 0.2), (", a ver, ", 0.2), (", mmm, ", 0.1), (", y... ", 0.1)]
        return self.rng.weighted(opciones)

    def lista(self, n: int) -> str:
        """Pide n cosas seguidas y devuelve el texto."""
        trozos: list[str] = []
        previo: Item | None = None
        for i in range(n):
            it = self.nuevo()
            texto, queda = self.segmento(it)
            if trozos:
                trozos.append(self._conector(previo, it, ultimo=i == n - 1))
            trozos.append(texto)
            if queda is not None:
                self.orden.append(queda)
            previo = queda or it
        return "".join(trozos)

    def construye(self) -> str:
        rng = self.rng
        partes: list[str] = []
        if rng.chance(0.12):
            self.tags.add("charla")
            partes.append(rng.choice(_CHARLA_PREVIA).replace("{n}", self.numero_suelto()))

        abre, cierra = rng.choice(_APERTURAS)
        n = rng.weighted(((1, 20), (2, 30), (3, 25), (4, 15), (5, 10)))
        principal = abre + self.lista(n) + cierra

        destino = rng.random()  # < 0.015 cancela, < 0.045 reinicia
        cierre = ""
        if rng.chance(0.4):
            cierre = rng.choice(_CIERRES).replace("{n}", self.numero_suelto())
            if destino < 0.045 and cierre in _CIERRES_NEGATIVOS:
                cierre = ""

        tardias: list[str] = []
        for _ in range(rng.weighted(((0, 62), (1, 28), (2, 10)))):
            for _intento in range(4):
                frase = self.tardia()
                if frase is not None:
                    tardias.append(frase)
                    break

        cierre_antes = bool(tardias) and rng.chance(0.5)
        if cierre_antes:
            principal += cierre
        partes.append(principal)
        for frase in tardias:
            partes.append(rng.choice([". ", ". ", ", ", "... "]) + frase)
        if not cierre_antes:
            partes.append(cierre)

        if destino < 0.015:
            self.tags.add("cancela_todo")
            self.orden.clear()
            partes.append(". " + rng.choice(_CANCELA))
        elif destino < 0.045:
            self.tags.add("reinicia")
            self.orden.clear()
            self.tags.discard("reparto")
            np = self.lista(rng.weighted(((1, 3), (2, 1))))
            partes.append(". " + rng.choice(_REINICIA).replace("{np}", np))

        texto = "".join(partes)
        if any(c.isdigit() for c in texto):
            self.tags.add("cifras")
        return re.sub(r"\bde el\b", "del", texto)

    def en_orden(self) -> str:
        """El pedido con las líneas en orden de mención (equivale al canónico)."""
        lineas = []
        for it in self.orden:
            partes = [(it.qty, it.mods)]
            if it.split:
                k, mod = it.split
                partes = [(it.qty - k, it.mods), (k, it.mods | {mod})]
            lineas += [f"{q} {'+'.join((it.prod, *sorted(mods)))}" for q, mods in partes]
        return "|".join(lineas)

    def pedido(self) -> Pedido:
        pedido = Pedido()
        for it in self.orden:
            if it.split:
                k, mod = it.split
                pedido.add(it.prod, it.qty - k, tuple(it.mods))
                pedido.add(it.prod, k, tuple(it.mods | {mod}))
            else:
                pedido.add(it.prod, it.qty, tuple(it.mods))
        return pedido


def genera(rng: Rng) -> Ejemplo:
    """Genera una comanda con su pedido de referencia."""
    while True:
        comanda = _Comanda(rng)
        limpio = comanda.construye()
        objetivo = formatea(comanda.pedido())
        texto = aplica_ruido(limpio, rng, comanda.tags)
        if (len(texto.encode("utf-8")) <= MAX_BYTES_ENTRADA
                and len(objetivo.encode("utf-8")) <= MAX_BYTES_SALIDA):
            return Ejemplo(texto, objetivo, tuple(sorted(comanda.tags)), comanda.en_orden())
