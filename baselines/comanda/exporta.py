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
    return onnx.load_model_from_string(buf.getvalue())


def cuantiza(m: onnx.ModelProto, min_int8: int = 256) -> onnx.ModelProto:
    """Matrices grandes a int8 con escala por tensor; el resto de floats a float16."""
    g = m.graph
    nuevos_nodos, nuevos_inits = [], []
    for init in g.initializer:
        w = numpy_helper.to_array(init)
        if w.dtype != np.float32 or w.size < 8:
            nuevos_inits.append(init)
            continue
        crudo = init.name + "_q"
        if w.ndim >= 2 and w.size >= min_int8:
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
    return m


def adelgaza(m: onnx.ModelProto) -> onnx.ModelProto:
    """Renombra tensores a nombres mínimos y borra metadatos."""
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
        f"Transformer a nivel de byte, d={c['d']}, {c['capas_enc']}+{c['capas_dec']} capas, "
        f"{punto['parametros']} parámetros"
        + ("" if args.sin_cuantizar else ", pesos int8") + ". Entrenado solo con el generador.")
    (carpeta / "meta.json").write_text(json.dumps({
        "nombre": carpeta.name, "autor": "model-golf", "hoyo": "comanda", "categoria": "trained",
        "track": "open", "descripcion": descripcion}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tam = (carpeta / "model.onnx").stat().st_size
    print(f"{carpeta.name}: {tam} bytes ({punto['parametros']} parámetros, "
          f"acierto en dev al entrenar {punto['acierto_dev']:.4f})")


if __name__ == "__main__":
    main()
