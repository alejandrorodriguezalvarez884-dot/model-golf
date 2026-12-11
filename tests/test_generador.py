import hashlib

from modelgolf.holes.comanda.canon import formatea, parse
from modelgolf.holes.comanda.carta import MODS, PRODUCTOS
from modelgolf.holes.comanda.datos import genera_conjunto, lee, reparte_salvajes
from modelgolf.holes.comanda.generador import (
    GENERADOR_VERSION,
    MAX_BYTES_ENTRADA,
    MAX_BYTES_SALIDA,
    genera,
)
from modelgolf.holes.comanda.lexico import FORMAS, MOD_TEXTOS, RACIONES
from modelgolf.holes.comanda.ruido import _con_erratas, sin_tildes
from modelgolf.rng import Rng

# Huella de las 300 primeras comandas de la semilla "huella". Si cambia, han
# cambiado los datos: sube GENERADOR_VERSION y actualiza esta constante.
HUELLA = (1, "f887f38049c25807")


def _muestra(semilla: str, n: int):
    rng = Rng(semilla)
    return [genera(rng) for _ in range(n)]


def test_rng_estable():
    rng = Rng("abc")
    assert [rng.below(1000) for _ in range(5)] == [124, 555, 719, 57, 295]


def test_lexico_cubre_la_carta():
    assert set(FORMAS) | set(RACIONES) == set(PRODUCTOS)
    assert not set(FORMAS) & set(RACIONES)
    assert set(MOD_TEXTOS) == set(MODS) - {"botella", "media", "tapa"}


def test_mismo_resultado_con_la_misma_semilla():
    assert _muestra("x", 50) == _muestra("x", 50)
    assert _muestra("x", 50) != _muestra("y", 50)


def test_huella_de_los_datos():
    texto = "\n".join(f"{e.texto}\t{e.objetivo}" for e in _muestra("huella", 300))
    assert (GENERADOR_VERSION, hashlib.sha256(texto.encode()).hexdigest()[:16]) == HUELLA


def test_objetivos_validos_y_dentro_de_limites():
    for e in _muestra("limites", 3000):
        assert formatea(parse(e.objetivo)) == e.objetivo
        assert parse(e.en_orden) == parse(e.objetivo)
        assert 0 < len(e.texto.encode()) <= MAX_BYTES_ENTRADA
        assert len(e.objetivo.encode()) <= MAX_BYTES_SALIDA
        assert "\n" not in e.texto and "\t" not in e.texto


def test_variedad():
    ejemplos = _muestra("variedad", 5000)
    tags = {t for e in ejemplos for t in e.tags}
    assert tags >= {
        "cantidad_al_vuelo", "cantidad_tardia", "cambio_al_vuelo", "cambio_tardio",
        "retirada_al_vuelo", "retirada_tardia", "mod_tardio", "otra_mas", "anadido_tardio",
        "reparto", "cancela_todo", "reinicia", "erratas", "sin_tildes", "abreviaturas", "cifras",
    }
    productos = {p for e in ejemplos for p, _, _ in parse(e.objetivo).lineas()}
    mods = {m for e in ejemplos for _, _, ms in parse(e.objetivo).lineas() for m in ms}
    assert productos == set(PRODUCTOS)
    assert mods == set(MODS)
    vacios = sum(1 for e in ejemplos if not e.objetivo)
    assert 0.01 < vacios / len(ejemplos) < 0.08


def test_conjunto_sin_repetidos_y_con_exclusion():
    base = genera_conjunto("conj", 300, "a")
    assert len({f["text"] for f in base}) == 300
    otra = genera_conjunto("conj", 300, "b", excluir={f["text"] for f in base[:100]})
    assert not {f["text"] for f in otra} & {f["text"] for f in base[:100]}


def test_sin_tildes():
    assert sin_tildes("caña de limón, güisqui", False) == "caña de limon, guisqui"
    assert sin_tildes("caña", True) == "cana"


def test_las_erratas_no_tocan_cantidades():
    rng = Rng("erratas")
    for _ in range(200):
        assert _con_erratas("cuatro cinco siete nueve media medias", rng, 3) == (
            "cuatro cinco siete nueve media medias"
        )


def test_reparte_salvajes(tmp_path):
    tsv = tmp_path / "s.tsv"
    tsv.write_text("".join(f"ponme {n} cañas ya\t{n} cana\n" for n in range(2, 14)), encoding="utf-8")
    ocultas, muestra = reparte_salvajes([tsv])
    assert (len(ocultas), len(muestra)) == (10, 2)
    assert not {f["text"] for f in ocultas} & {f["text"] for f in muestra}


def test_muestra_publica_de_salvajes():
    filas = lee("data/comanda/salvajes_muestra.jsonl")
    assert len(filas) >= 40
    for f in filas:
        assert formatea(parse(f["target"])) == f["target"]
