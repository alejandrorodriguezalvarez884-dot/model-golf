import json
import shutil
import subprocess
import sys

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from modelgolf.evaluar import _perfil_sandbox, evalua, lee_meta, puntua
from modelgolf.hoyo import hoyo
from modelgolf.juguete import modelo_constante
from modelgolf.validador import operadores_fuera_de_mcu, valida_modelo

TOPE = 1_048_576
META = {"nombre": "prueba", "autor": "tests", "hoyo": "comanda", "categoria": "hand-coded"}


def _guarda(modelo, tmp_path, nombre="model.onnx"):
    ruta = tmp_path / nombre
    onnx.save_model(modelo, str(ruta))
    return ruta


def _envio(tmp_path, respuesta="1 cana", meta=META):
    carpeta = tmp_path / "envio"
    carpeta.mkdir()
    _guarda(modelo_constante(respuesta), carpeta)
    (carpeta / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return carpeta


def _test(tmp_path, filas):
    ruta = tmp_path / "test.jsonl"
    ruta.write_text("".join(json.dumps(f, ensure_ascii=False) + "\n" for f in filas), encoding="utf-8")
    return ruta


FILAS = [
    {"id": "a", "text": "una caña", "target": "1 cana", "tags": []},
    {"id": "b", "text": "dos cañas", "target": "2 cana", "tags": ["cifras"]},
    {"id": "c", "text": "échame una caña anda", "target": "1 cana", "tags": ["salvaje"]},
]


# ---------------------------------------------------------------- validador

def test_modelo_de_juguete_es_valido(tmp_path):
    assert valida_modelo(_guarda(modelo_constante("1 cana"), tmp_path), TOPE) == []


def test_rechaza_por_tamano(tmp_path):
    ruta = _guarda(modelo_constante("1 cana"), tmp_path)
    assert "supera el tope" in valida_modelo(ruta, 100)[0]


def test_rechaza_basura(tmp_path):
    ruta = tmp_path / "model.onnx"
    ruta.write_bytes(b"\xff\x00esto no es un onnx" * 10)
    assert valida_modelo(ruta, TOPE)
    assert valida_modelo(tmp_path / "no-existe.onnx", TOPE)


def _con_nodo_extra(nodo, opsets=None):
    m = modelo_constante("1 cana")
    m.graph.node.append(nodo)
    for o in opsets or []:
        m.opset_import.append(o)
    return m


def test_rechaza_operador_fuera_de_lista(tmp_path):
    m = _con_nodo_extra(helper.make_node("RandomNormalLike", ["logits"], ["x"]))
    assert any("RandomNormalLike" in p for p in valida_modelo(_guarda(m, tmp_path), TOPE))


def test_rechaza_dominio_custom(tmp_path):
    m = _con_nodo_extra(helper.make_node("Truco", ["logits"], ["x"], domain="com.trampa"),
                        [helper.make_opsetid("com.trampa", 1)])
    problemas = valida_modelo(_guarda(m, tmp_path), TOPE)
    assert any("dominio" in p for p in problemas)


def test_rechaza_control_de_flujo(tmp_path):
    cuerpo = helper.make_graph([helper.make_node("Identity", ["a"], ["b"])], "cuerpo", [],
                               [helper.make_tensor_value_info("b", TensorProto.FLOAT, None)])
    m = _con_nodo_extra(helper.make_node("If", ["cond"], ["x"], then_branch=cuerpo, else_branch=cuerpo))
    problemas = valida_modelo(_guarda(m, tmp_path), TOPE)
    assert any("If" in p for p in problemas)


def test_rechaza_datos_externos(tmp_path):
    m = modelo_constante("1 cana")
    t = m.graph.initializer[0]
    t.data_location = TensorProto.EXTERNAL
    entrada = t.external_data.add()
    entrada.key, entrada.value = "location", "/etc/passwd"
    ruta = tmp_path / "model.onnx"
    ruta.write_bytes(m.SerializeToString())
    assert any("externos" in p for p in valida_modelo(ruta, TOPE))


def test_rechaza_contrato_de_entradas(tmp_path):
    m = modelo_constante("1 cana")
    m.graph.input[0].name = "texto"
    assert any("entradas" in p for p in valida_modelo(_guarda(m, tmp_path), TOPE))
    m = modelo_constante("1 cana")
    m.graph.input[0].type.tensor_type.elem_type = TensorProto.FLOAT
    assert any("int64" in p for p in valida_modelo(_guarda(m, tmp_path), TOPE))
    m = modelo_constante("1 cana")
    m.graph.output[0].name = "salida"
    assert any("salida" in p for p in valida_modelo(_guarda(m, tmp_path), TOPE))


def test_operadores_fuera_de_mcu(tmp_path):
    assert "OneHot" in operadores_fuera_de_mcu(_guarda(modelo_constante("1 cana"), tmp_path))


# ---------------------------------------------------------------- meta y puntuación

def test_meta(tmp_path):
    assert lee_meta(tmp_path)[1]  # no hay meta.json
    (tmp_path / "meta.json").write_text(json.dumps(META), encoding="utf-8")
    meta, problemas = lee_meta(tmp_path)
    assert problemas == [] and meta["track"] == "open"
    (tmp_path / "meta.json").write_text(json.dumps({**META, "categoria": "magia"}), encoding="utf-8")
    assert lee_meta(tmp_path)[1]


def test_puntua():
    r = puntua(FILAS, {"a": "1 cana", "b": "1 cana", "c": None}, hoyo("comanda"))
    assert (r["aciertos"], r["total"], r["invalidas"]) == (1, 3, 1)
    assert r["por_parte"]["sintetico"] == {"n": 2, "acierto": 0.5}
    assert r["por_parte"]["salvaje"] == {"n": 1, "acierto": 0.0}
    assert set(r["por_fenomeno"]) == {"cifras", "ninguno"}


# ---------------------------------------------------------------- de punta a punta

def test_evalua_de_punta_a_punta(tmp_path):
    r = evalua(_envio(tmp_path), _test(tmp_path, FILAS))
    assert r["estado"] == "ok"
    assert (r["aciertos"], r["total"]) == (2, 3)
    assert r["bytes"] == (tmp_path / "envio" / "model.onnx").stat().st_size
    assert r["pasa"] is False
    assert r["por_parte"]["salvaje"]["acierto"] == 1.0


def test_respuesta_que_no_termina_es_invalida(tmp_path):
    r = evalua(_envio(tmp_path, respuesta="1 cana|" * 40), _test(tmp_path, FILAS))
    assert r["estado"] == "ok" and r["invalidas"] == 3 and r["aciertos"] == 0


def test_utf8_roto_es_invalido(tmp_path):
    carpeta = _envio(tmp_path)
    m = modelo_constante("x")
    m.graph.initializer[0].CopyFrom(numpy_helper.from_array(np.array([0xC3, 0], dtype=np.int64), "tabla"))
    onnx.save_model(m, str(carpeta / "model.onnx"))
    r = evalua(carpeta, _test(tmp_path, FILAS))
    assert r["estado"] == "ok" and r["invalidas"] == 3


def test_envio_descalificado_por_grafo(tmp_path):
    carpeta = _envio(tmp_path)
    m = _con_nodo_extra(helper.make_node("RandomNormalLike", ["logits"], ["x"]))
    onnx.save_model(m, str(carpeta / "model.onnx"))
    r = evalua(carpeta, _test(tmp_path, FILAS))
    assert r["estado"] == "descalificado" and "RandomNormalLike" in r["motivo"]


def test_envio_descalificado_por_salida_mal_formada(tmp_path):
    carpeta = _envio(tmp_path)
    m = modelo_constante("1 cana")
    m.graph.initializer[3].CopyFrom(numpy_helper.from_array(np.array([300], dtype=np.int64), "profundidad"))
    m.graph.output[0].type.tensor_type.shape.dim[1].dim_value = 300
    onnx.save_model(m, str(carpeta / "model.onnx"))
    r = evalua(carpeta, _test(tmp_path, FILAS))
    assert r["estado"] == "descalificado" and "logits" in r["motivo"]


@pytest.mark.skipif(sys.platform != "darwin" or not shutil.which("sandbox-exec"),
                    reason="solo con sandbox-exec de macOS")
def test_el_sandbox_corta_red_y_escritura(tmp_path):
    dentro, fuera = tmp_path / "dentro", tmp_path / "fuera"
    dentro.mkdir(), fuera.mkdir()
    import os
    perfil = _perfil_sandbox(os.path.realpath(dentro))
    codigo = (
        "import socket, sys\n"
        "r = []\n"
        "try:\n    socket.create_connection(('1.1.1.1', 53), timeout=2); r.append('red')\n"
        "except OSError: pass\n"
        f"try:\n    open({str(os.path.realpath(fuera) + '/x')!r}, 'w').write('x'); r.append('fuera')\n"
        "except OSError: pass\n"
        f"open({str(os.path.realpath(dentro) + '/x')!r}, 'w').write('x')\n"
        "print(','.join(r))\n"
    )
    proc = subprocess.run(["sandbox-exec", "-p", perfil, sys.executable, "-I", "-c", codigo],
                          capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == ""
    assert (dentro / "x").exists() and not (fuera / "x").exists()
