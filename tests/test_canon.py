import pytest

from modelgolf.holes.comanda.canon import (
    Pedido,
    PedidoInvalido,
    a_json,
    acierta,
    desde_json,
    formatea,
    parse,
)


def test_ida_y_vuelta_canonica():
    texto = "1 cafe_leche+descafeinado+leche_avena|3 cana"
    assert formatea(parse(texto)) == texto


def test_formatea_ordena_lineas_y_mods():
    assert formatea(parse("3 cana|1 cafe_leche+leche_avena+descafeinado")) == (
        "1 cafe_leche+descafeinado+leche_avena|3 cana"
    )


def test_lineas_iguales_se_suman():
    assert parse("1 cana|2 cana") == parse("3 cana")
    assert parse("1 cana|2 cana+sin_alcohol") != parse("3 cana")


def test_pedido_vacio():
    assert len(parse("")) == 0
    assert formatea(Pedido()) == ""
    assert a_json(Pedido()) == {"items": []}


def test_json_ida_y_vuelta():
    pedido = parse("2 bravas+media|1 agua+fria+grande")
    datos = a_json(pedido)
    assert datos["items"][0] == {
        "producto": "agua",
        "cantidad": 1,
        "modificadores": ["fria", "grande"],
    }
    assert desde_json(datos) == pedido


@pytest.mark.parametrize(
    "texto",
    [
        "cana",  # sin cantidad
        "0 cana",
        "03 cana",
        "100 cana",
        "2  cana",  # dos espacios
        " 2 cana",
        "2 cana ",
        "2 cana|",
        "|2 cana",
        "2 cerveza",  # producto que no existe
        "2 cana+descafeinado",  # modificador de otro producto
        "2 cana+sin_alcohol+sin_alcohol",  # repetido
        "1 bravas+media+tapa",  # incompatibles
        "1 agua+fria+del_tiempo",
        "2 cana+",
        "2 Cana",
        "60 cana|60 cana",  # la suma se sale de rango
    ],
)
def test_parse_rechaza(texto):
    with pytest.raises(PedidoInvalido):
        parse(texto)


def test_desde_json_rechaza_basura():
    for datos in ({}, {"items": [{"producto": "cana"}]}, {"items": [{"producto": "cana", "cantidad": True}]}):
        with pytest.raises(PedidoInvalido):
            desde_json(datos)


def test_acierta():
    ref = "1 cafe_leche+descafeinado|3 cana"
    assert acierta("3 cana|1 cafe_leche+descafeinado", ref)
    assert acierta("2 cana|1 cafe_leche+descafeinado|1 cana", ref)
    assert not acierta("3 cana", ref)
    assert not acierta("3 cana|1 cafe_leche", ref)
    assert not acierta("basura", ref)
    assert acierta("", "")
