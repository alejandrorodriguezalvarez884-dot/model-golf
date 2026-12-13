"""Exporta un baseline entrenado a un envío: model.onnx cuantizado + meta.json.

    uv run python baselines/comanda/exporta.py --nombre mediano

Pasos: exportar a ONNX con el contrato del hoyo, pasar los pesos a int8
(matrices) y float16 (vectores) y quitar del grafo todo lo que no hace falta
(nombres largos, metadatos), que en modelos de pocos KB pesa lo suyo.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, str(Path(__file__).parent))
from modelo import Comandero, ParaExportar  # noqa: E402

AQUI = Path(__file__).parent
RAIZ = AQUI.parent.parent


def a_onnx(modelo: Comandero) -> onnx.ModelProto:
    modelo = modelo.eval().cpu()
    src = torch.randint(1, 255, (1, 11))
    prefix = torch.zeros(1, 5, dtype=torch.long)
    buf = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            ParaExportar(modelo), (src, prefix), buf, dynamo=False, opset_version=17,
            input_names=["src", "prefix"], output_names=["logits"],
            dynamic_axes={"src": {1: "S"}, "prefix": {1: "T"}}, do_constant_folding=False,
        )
    return pliega_transpuestas(onnx.load_model_from_string(buf.getvalue()))


def pliega_transpuestas(m: onnx.ModelProto) -> onnx.ModelProto:
    """Guarda ya transpuestos los pesos que el grafo solo usa transpuestos."""
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    usos: dict[str, list] = {}
    for nodo in g.node:
        for x in nodo.input:
            if x in inits:
                usos.setdefault(x, []).append(nodo)
    alias: dict[str, str] = {}
    for nombre, nodos in usos.items():
        perms = {tuple(a.ints) for n in nodos for a in n.attribute if a.name == "perm"}
        if all(n.op_type == "Transpose" for n in nodos) and len(perms) == 1:
            w = numpy_helper.to_array(inits[nombre]).transpose(perms.pop())
            inits[nombre].CopyFrom(numpy_helper.from_array(np.ascontiguousarray(w), nombre))
            for n in nodos:
                alias[n.output[0]] = nombre
    nodos = [n for n in g.node if not (n.op_type == "Transpose" and n.output[0] in alias)]
    for n in nodos:
        n.input[:] = [alias.get(x, x) for x in n.input]
    del g.node[:]
    g.node.extend(nodos)
    return m


def int4(nombre: str, q: np.ndarray) -> TensorProto:
    """Tensor INT4 empaquetado: dos valores por byte, el primero en el nibble bajo."""
    f = q.flatten().astype(np.uint8) & 15
    if len(f) % 2:
        f = np.append(f, 0)
    t = TensorProto(name=nombre, data_type=TensorProto.INT4, dims=q.shape)
    t.raw_data = (f[0::2] | (f[1::2] << 4)).astype(np.uint8).tobytes()
    return t


def en_rejilla(w: np.ndarray, n: int = 7):
    """Si w ya está en una rejilla de 4 bits (k·escala, |k| ≤ n), devuelve (k, escala)."""
    a = np.abs(w[w != 0])
    if a.size == 0:
        return None
    escala = float(a.max()) / n
    for tope in range(n, 0, -1):  # el mayor |k| presente puede ser menor que n
        escala = float(a.max()) / tope
        k = w / escala
        if np.abs(k - np.round(k)).max() < 1e-3:
            return np.round(k).astype(np.int8), escala
    return None


def cuantiza(m: onnx.ModelProto, min_int8: int = 256) -> onnx.ModelProto:
    """Matrices grandes a int8 con escala por tensor (o a int4 si ya vienen en una
    rejilla de 4 bits); el resto de floats a float16."""
    g = m.graph
    nuevos_nodos, nuevos_inits, a_opset_21 = [], [], False
    for init in g.initializer:
        w = numpy_helper.to_array(init)
        if w.dtype != np.float32 or w.size < 8:
            nuevos_inits.append(init)
            continue
        crudo = init.name + "_q"
        rejilla = en_rejilla(w) if w.ndim >= 2 and w.size >= min_int8 else None
        if rejilla is not None:
            nuevos_inits += [int4(crudo, rejilla[0]),
                             numpy_helper.from_array(np.array(rejilla[1], dtype=np.float32), crudo + "s")]
            nuevos_nodos.append(helper.make_node("DequantizeLinear", [crudo, crudo + "s"], [init.name]))
            a_opset_21 = True
        elif w.ndim >= 2 and w.size >= min_int8:
            escala = float(np.abs(w).max()) / 127.0 or 1.0
            q = np.clip(np.round(w / escala), -127, 127).astype(np.int8)
            nuevos_inits += [numpy_helper.from_array(q, crudo),
                             numpy_helper.from_array(np.array(escala, dtype=np.float32), crudo + "s")]
            nuevos_nodos.append(helper.make_node("DequantizeLinear", [crudo, crudo + "s"], [init.name]))
        else:
            nuevos_inits.append(numpy_helper.from_array(w.astype(np.float16), crudo))
            nuevos_nodos.append(helper.make_node("Cast", [crudo], [init.name], to=TensorProto.FLOAT))
    nodos = nuevos_nodos + list(g.node)
    del g.initializer[:]
    g.initializer.extend(nuevos_inits)
    del g.node[:]
    g.node.extend(nodos)
    if a_opset_21:  # INT4 existe desde el opset 21
        m.ir_version = max(m.ir_version, 10)
        m.opset_import[0].version = 21
    return m


def sin_repetidos(m: onnx.ModelProto) -> onnx.ModelProto:
    """Quita los nodos Identity y deja una sola copia de cada constante repetida.

    Con capas compartidas el grafo repite las mismas constantes de forma en cada
    pasada; en un modelo de pocos KB eso pesa.
    """
    g = m.graph
    alias: dict[str, str] = {}
    vistos: dict[bytes, str] = {}
    inits, nodos = [], []
    for init in g.initializer:
        copia = TensorProto()
        copia.CopyFrom(init)
        copia.name = ""
        clave = copia.SerializeToString()
        if clave in vistos and len(clave) < 64:
            alias[init.name] = vistos[clave]
        else:
            vistos.setdefault(clave, init.name)
            inits.append(init)
    salidas = {s.name for s in g.output}
    for nodo in g.node:
        nodo.input[:] = [alias.get(x, x) for x in nodo.input]
        if nodo.op_type == "Identity" and nodo.output[0] not in salidas:
            alias[nodo.output[0]] = nodo.input[0]
        elif nodo.op_type == "Constant" and len(nodo.attribute) == 1 and nodo.attribute[0].name == "value":
            t = TensorProto()
            t.CopyFrom(nodo.attribute[0].t)
            t.name = ""
            clave = t.SerializeToString()
            if clave not in vistos:
                t.name = nodo.output[0]
                vistos[clave] = t.name
                inits.append(t)
            alias[nodo.output[0]] = vistos[clave]
        else:
            nodos.append(nodo)
    del g.initializer[:]
    g.initializer.extend(inits)
    del g.node[:]
    g.node.extend(nodos)
    return m


def adelgaza(m: onnx.ModelProto) -> onnx.ModelProto:
    """Renombra tensores a nombres mínimos y borra metadatos."""
    m = sin_repetidos(m)
    g = m.graph
    fijos = {"src", "prefix", "logits"}
    nombres: dict[str, str] = {}

    def corto(nombre: str) -> str:
        if nombre in fijos or nombre == "":
            return nombre
        if nombre not in nombres:
            n, s = len(nombres), ""
            while True:
                s = "abcdefghijklmnopqrstuvwxyz"[n % 26] + s
                n = n // 26 - 1
                if n < 0:
                    break
            nombres[nombre] = s if s not in fijos else s + "_"
        return nombres[nombre]

    for init in g.initializer:
        init.name = corto(init.name)
        init.doc_string = ""
    for nodo in g.node:
        nodo.name = ""
        nodo.doc_string = ""
        nodo.input[:] = [corto(x) for x in nodo.input]
        nodo.output[:] = [corto(x) for x in nodo.output]
    del g.value_info[:]
    inicializados = {i.name for i in g.initializer}
    entradas = [e for e in g.input if e.name in fijos]
    del g.input[:]
    g.input.extend(entradas)
    assert not inicializados & fijos
    g.name = "g"
    g.doc_string = ""
    m.producer_name = m.producer_version = m.doc_string = m.domain = ""
    del m.metadata_props[:]
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nombre", required=True)
    ap.add_argument("--envio", help="nombre de la carpeta del envío (por defecto baseline-<nombre>)")
    ap.add_argument("--sin-cuantizar", action="store_true")
    ap.add_argument("--descripcion", default="")
    ap.add_argument("--autor", default="model-golf")
    args = ap.parse_args()

    punto = torch.load(AQUI / "pesos" / f"{args.nombre}.pt", map_location="cpu")
    modelo = Comandero(**punto["config"])
    modelo.load_state_dict(punto["estado"])

    m = a_onnx(modelo)
    if not args.sin_cuantizar:
        m = cuantiza(m)
    m = adelgaza(m)
    onnx.checker.check_model(m)

    carpeta = RAIZ / "submissions" / "comanda" / (args.envio or f"baseline-{args.nombre}")
    carpeta.mkdir(parents=True, exist_ok=True)
    onnx.save_model(m, str(carpeta / "model.onnx"))
    c = punto["config"]
    descripcion = args.descripcion or (
        f"Transformer a nivel de byte, d={c['d']}, {c['capas_enc']}+{c['capas_dec']} capas"
        + (" compartidas" if c.get("comparte") else "") + ", "
        f"{punto['parametros']} parámetros"
        + ("" if args.sin_cuantizar else ", pesos int8") + ". Entrenado solo con el generador.")
    (carpeta / "meta.json").write_text(json.dumps({
        "nombre": carpeta.name, "autor": args.autor, "hoyo": "comanda", "categoria": "trained",
        "track": "open", "descripcion": descripcion}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tam = (carpeta / "model.onnx").stat().st_size
    print(f"{carpeta.name}: {tam} bytes ({punto['parametros']} parámetros, "
          f"acierto en dev al entrenar {punto['acierto_dev']:.4f})")


if __name__ == "__main__":
    main()
