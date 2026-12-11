"""Modelos de juguete escritos a mano, para probar el harness y como ejemplo.

    python -m modelgolf.juguete "1 cana" submissions/comanda/siempre-una-cana/model.onnx
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def modelo_constante(respuesta: str) -> onnx.ModelProto:
    """Un modelo que ignora la comanda y contesta siempre lo mismo.

    Mira solo cuántos bytes lleva generados y saca el siguiente de una tabla.
    """
    tabla = np.array([*respuesta.encode("utf-8"), 0], dtype=np.int64)
    nodos = [
        helper.make_node("Shape", ["prefix"], ["forma"]),
        helper.make_node("Gather", ["forma", "uno"], ["t"]),
        helper.make_node("Sub", ["t", "uno"], ["pos"]),
        helper.make_node("Min", ["pos", "ultimo"], ["pos_ok"]),
        helper.make_node("Gather", ["tabla", "pos_ok"], ["byte"]),
        helper.make_node("OneHot", ["byte", "profundidad", "valores"], ["logits"]),
    ]
    inits = [
        numpy_helper.from_array(tabla, "tabla"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "uno"),
        numpy_helper.from_array(np.array([len(tabla) - 1], dtype=np.int64), "ultimo"),
        numpy_helper.from_array(np.array([256], dtype=np.int64), "profundidad"),
        numpy_helper.from_array(np.array([0.0, 1.0], dtype=np.float32), "valores"),
    ]
    grafo = helper.make_graph(
        nodos, "constante",
        [helper.make_tensor_value_info("src", TensorProto.INT64, [1, "S"]),
         helper.make_tensor_value_info("prefix", TensorProto.INT64, [1, "T"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 256])],
        inits,
    )
    modelo = helper.make_model(grafo, opset_imports=[helper.make_opsetid("", 13)],
                               producer_name="modelgolf")
    modelo.ir_version = 8
    return modelo


def main(argv: list[str]) -> None:
    respuesta, ruta = argv
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(modelo_constante(respuesta), ruta)
    print(f"{Path(ruta).stat().st_size} bytes -> {ruta}")


if __name__ == "__main__":
    main(sys.argv[1:])
