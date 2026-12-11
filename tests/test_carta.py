import json
import re

from modelgolf.holes.comanda.carta import EXCLUSIVOS, MODS, PRODUCTOS, carta_dict

ID = re.compile(r"[a-z][a-z_]*[a-z]")


def test_ids_bien_formados():
    for nombre in [*PRODUCTOS, *MODS]:
        assert ID.fullmatch(nombre), nombre


def test_productos_y_mods_no_comparten_nombre():
    assert not set(PRODUCTOS) & set(MODS)


def test_todo_mod_de_producto_existe():
    for prod in PRODUCTOS.values():
        assert prod.mods <= set(MODS), prod.id


def test_todo_mod_se_usa():
    usados = set().union(*(p.mods for p in PRODUCTOS.values()))
    assert usados == set(MODS)


def test_exclusivos_son_mods_conocidos():
    for grupo in EXCLUSIVOS:
        assert len(grupo) >= 2 and grupo <= set(MODS)


def test_tamano_de_la_carta():
    assert 60 <= len(PRODUCTOS) <= 100


def test_carta_serializable():
    datos = json.loads(json.dumps(carta_dict()))
    assert len(datos["productos"]) == len(PRODUCTOS)
