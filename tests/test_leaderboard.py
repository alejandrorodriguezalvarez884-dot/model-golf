import json

from modelgolf.holes.comanda.canon import parse
from modelgolf.hoyo import hoyo
from modelgolf.leaderboard import FICHAS, clasifica, genera, pagina, pasa

H = hoyo("comanda")


def _r(envio, bytes_, acierto, **extra):
    r = {"envio": envio, "nombre": envio, "autor": "tests", "categoria": "trained",
         "estado": "ok", "bytes": bytes_, "acierto": acierto, "fecha": "2026-01-01",
         "harness": 1, "segundos": 1.0}
    r.update(extra)
    return r


def test_ranking_por_bytes_entre_los_que_pasan():
    rs = [_r("gordo", 900_000, 0.95), _r("fino", 100_000, 0.81), _r("flojo", 10, 0.5),
          _r("roto", 10, 0.0, estado="descalificado", motivo="operador prohibido")]
    dentro, fuera, desc = clasifica(rs, H)
    assert [r["envio"] for r in dentro] == ["fino", "gordo"]
    assert [r["envio"] for r in fuera] == ["flojo"]
    assert [r["envio"] for r in desc] == ["roto"]


def test_empate_de_bytes_gana_el_mas_certero_y_luego_el_mas_antiguo():
    rs = [_r("b", 500, 0.85), _r("a", 500, 0.90),
          _r("nuevo", 400, 0.9, fecha="2026-02-01"), _r("viejo", 400, 0.9, fecha="2026-01-01")]
    dentro, _, _ = clasifica(rs, H)
    assert [r["envio"] for r in dentro] == ["viejo", "nuevo", "a", "b"]


def test_pasa_usa_las_reglas_vigentes_y_no_lo_guardado():
    assert pasa(_r("x", 10, H.umbral, pasa=False), H)
    assert not pasa(_r("x", 10, H.umbral - 0.001, pasa=True), H)
    assert not pasa(_r("x", H.tope_bytes + 1, 1.0), H)


def test_el_texto_del_participante_se_escapa():
    malo = '<script>alert(1)</script>'
    html = pagina({"comanda": [_r("x", 10, 0.99, nombre=malo, autor=malo, descripcion=malo),
                               _r("y", 10, 0.0, estado="descalificado", motivo=malo, nombre=malo)]})
    assert "<script>" not in html
    assert "&lt;script&gt;" in html


def test_genera_la_pagina(tmp_path):
    carpeta = tmp_path / "results" / "comanda"
    carpeta.mkdir(parents=True)
    (carpeta / "uno.json").write_text(json.dumps(_r("uno", 123_456, 0.9)), encoding="utf-8")
    destino = genera(tmp_path / "results", tmp_path / "site", repo="https://example.org/r")
    html = destino.read_text(encoding="utf-8")
    assert "123.456" in html and "90,0 %" in html
    assert 'href="https://example.org/r/blob/main/RULES.md"' in html


def test_pagina_sin_envios():
    assert "Nadie ha pasado el umbral" in pagina({"comanda": []})


def test_el_ejemplo_de_la_ficha_es_un_pedido_valido():
    parse(FICHAS["comanda"]["salida"])
