"""Ruido de escritura: tildes que faltan, erratas, abreviaturas de chat."""

from __future__ import annotations

import re
import unicodedata

from modelgolf.rng import Rng

_VECINAS = {
    "a": "qsz", "b": "vgn", "c": "xvd", "d": "sfe", "e": "wrd", "f": "dgr", "g": "fht",
    "h": "gjy", "i": "uok", "j": "hku", "k": "jli", "l": "kñp", "m": "n", "n": "bm",
    "o": "ipl", "p": "oñ", "q": "wa", "r": "etf", "s": "adw", "t": "ryg", "u": "yij",
    "v": "cb", "w": "qes", "x": "zc", "y": "tuh", "z": "xa",
}

# Palabras que nunca llevan errata: cambiarían la cantidad o el tamaño.
_PROTEGIDAS = frozenset(
    "un uno una unos unas dos tres cuatro cinco seis siete ocho nueve diez once doce "
    "media medio medias medios docena otro otra otros otras".split()
)

_ABREVIATURAS = (
    (r"\bpor favor\b", ("porfa", "xfa", "porfi")),
    (r"\bque\b", ("q", "q", "k")),
    (r"\bpara\b", ("pa",)),
    (r"\btambién\b", ("tb", "tmb")),
)


def sin_tildes(texto: str, tambien_enie: bool) -> str:
    out = []
    for ch in texto:
        if ch in "ñÑ" and not tambien_enie:
            out.append(ch)
            continue
        base = unicodedata.normalize("NFD", ch)
        out.append("".join(c for c in base if unicodedata.category(c) != "Mn"))
    return "".join(out)


def _errata(palabra: str, rng: Rng) -> str:
    i = rng.between(1, len(palabra) - 2)
    tipo = rng.below(4)
    if tipo == 0:  # letras bailadas
        return palabra[:i] + palabra[i + 1] + palabra[i] + palabra[i + 2:]
    if tipo == 1:  # letra comida
        return palabra[:i] + palabra[i + 1:]
    if tipo == 2:  # letra repetida
        return palabra[:i] + palabra[i] + palabra[i:]
    vecinas = _VECINAS.get(palabra[i])
    if not vecinas:
        return palabra[:i] + palabra[i + 1:]
    return palabra[:i] + rng.choice(vecinas) + palabra[i + 1:]


def _con_erratas(texto: str, rng: Rng, cuantas: int) -> str:
    palabras = texto.split(" ")
    candidatas = []
    for i, p in enumerate(palabras):
        nucleo = p.rstrip(",.:;?!")
        if len(nucleo) >= 5 and nucleo.isalpha() and sin_tildes(nucleo.lower(), True) not in _PROTEGIDAS:
            candidatas.append(i)
    for i in rng.shuffled(candidatas)[:cuantas]:
        nucleo = palabras[i].rstrip(",.:;?!")
        palabras[i] = _errata(nucleo, rng) + palabras[i][len(nucleo):]
    return " ".join(palabras)


def _mayusculas_de_frase(texto: str) -> str:
    return re.sub(r"(^|[.?!] )([¿¡]?)(\w)", lambda m: m[1] + m[2] + m[3].upper(), texto)


def aplica_ruido(texto: str, rng: Rng, tags: set[str]) -> str:
    """Aplica ruido de escritura a un texto limpio y en minúsculas."""
    if rng.chance(0.12):
        tags.add("abreviaturas")
        for patron, opciones in _ABREVIATURAS:
            texto = re.sub(patron, rng.choice(opciones), texto)

    r = rng.random()
    if r < 0.31:
        tags.add("sin_tildes")
        texto = sin_tildes(texto, tambien_enie=r < 0.06)

    if rng.chance(0.25):
        tags.add("sin_puntuacion")
        texto = texto.replace("...", " ")
        texto = re.sub(r"[,.:;](?=\s|$)", "", texto)
        texto = re.sub(r"[¿?¡!]", "", texto)

    if rng.chance(0.25):
        tags.add("erratas")
        texto = _con_erratas(texto, rng, rng.between(1, 3))

    r = rng.random()
    if r < 0.40:
        texto = _mayusculas_de_frase(texto)
    elif r < 0.42:
        texto = texto.upper()

    return re.sub(r"\s+", " ", texto).strip()
