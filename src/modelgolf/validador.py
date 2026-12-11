"""Comprobaciones estáticas de un model.onnx antes de ejecutarlo.

Nada de aquí ejecuta el modelo. Se mira que el fichero sea un grafo ONNX
corriente, hecho solo con operadores de la lista blanca, sin datos externos
ni control de flujo, y que respete el contrato de entradas y salidas.
"""

from __future__ import annotations

import os
from pathlib import Path

import onnx
from onnx import AttributeProto, TensorProto

OPSET_MIN = 13
OPSET_MAX = 21
MAX_NODOS = 20_000

ENTRADAS = ("src", "prefix")
SALIDA = "logits"

OPERADORES_PERMITIDOS = frozenset("""
    Abs Add And ArgMax ArgMin AveragePool BatchNormalization Cast Ceil Clip Concat Constant
    ConstantOfShape Conv ConvInteger Cos CumSum DequantizeLinear Div Dropout DynamicQuantizeLinear
    Einsum Elu Equal Erf Exp Expand Flatten Floor GRU Gather GatherElements GatherND Gelu Gemm
    GlobalAveragePool GlobalMaxPool Greater GreaterOrEqual HardSigmoid HardSwish Identity
    InstanceNormalization LSTM LayerNormalization LeakyRelu Less LessOrEqual Log LogSoftmax
    MatMul MatMulInteger Max MaxPool Min Mod Mul Neg Not OneHot Or PRelu Pad Pow
    QLinearConv QLinearMatMul QuantizeLinear RNN Range Reciprocal ReduceL2 ReduceMax ReduceMean
    ReduceMin ReduceProd ReduceSum Relu Reshape Round Selu Shape Sigmoid Sign Sin Size Slice Softmax
    Softplus Softsign Split Sqrt Squeeze Sub Tanh Tile TopK Transpose Trilu Unsqueeze Where Xor
""".split())

# Subconjunto previsto para la categoría microcontrolador (aún sin abrir):
# lo que suelen soportar los runtimes int8 de microcontrolador.
OPERADORES_MCU = frozenset("""
    Add ArgMax AveragePool Concat Constant Conv DequantizeLinear Gather Gemm GlobalAveragePool
    MatMul MatMulInteger Max MaxPool Min Mul QLinearConv QLinearMatMul QuantizeLinear Relu Reshape
    Sigmoid Slice Softmax Squeeze Sub Tanh Transpose Unsqueeze
""".split())

_DOMINIOS = ("", "ai.onnx")


def _tensor_problemas(t: TensorProto, donde: str) -> list[str]:
    problemas = []
    if t.data_location == TensorProto.EXTERNAL or len(t.external_data) > 0:
        problemas.append(f"{donde}: datos externos no permitidos")
    if t.data_type == TensorProto.STRING:
        problemas.append(f"{donde}: tensores de cadenas no permitidos")
    return problemas


def valida_modelo(ruta: str | Path, tope_bytes: int) -> list[str]:
    """Devuelve la lista de problemas; vacía si el modelo es admisible."""
    ruta = Path(ruta)
    if not ruta.is_file():
        return [f"no existe {ruta.name}"]
    tam = os.path.getsize(ruta)
    if tam > tope_bytes:
        return [f"tamaño {tam} bytes: supera el tope de {tope_bytes}"]

    try:
        modelo = onnx.load_model(str(ruta), load_external_data=False)
    except Exception as exc:  # protobuf corrupto, etc.
        return [f"no es un ONNX legible: {type(exc).__name__}"]

    problemas: list[str] = []
    g = modelo.graph

    if len(modelo.functions) > 0:
        problemas.append("funciones locales no permitidas")
    if len(modelo.training_info) > 0:
        problemas.append("información de entrenamiento no permitida")
    for opset in modelo.opset_import:
        if opset.domain not in _DOMINIOS:
            problemas.append(f"dominio de operadores no permitido: {opset.domain!r}")
        elif not OPSET_MIN <= opset.version <= OPSET_MAX:
            problemas.append(f"opset {opset.version} fuera de [{OPSET_MIN}, {OPSET_MAX}]")

    if len(g.node) > MAX_NODOS:
        problemas.append(f"demasiados nodos: {len(g.node)}")
    if len(g.sparse_initializer) > 0:
        problemas.append("inicializadores dispersos no permitidos")

    for nodo in g.node:
        if nodo.domain not in _DOMINIOS:
            problemas.append(f"operador de dominio no permitido: {nodo.domain}.{nodo.op_type}")
        elif nodo.op_type not in OPERADORES_PERMITIDOS:
            problemas.append(f"operador no permitido: {nodo.op_type}")
        for attr in nodo.attribute:
            if attr.type in (AttributeProto.GRAPH, AttributeProto.GRAPHS):
                problemas.append(f"subgrafo no permitido en {nodo.op_type}")
            if attr.type == AttributeProto.TENSOR:
                problemas += _tensor_problemas(attr.t, f"constante de {nodo.op_type}")
            for t in attr.tensors:
                problemas += _tensor_problemas(t, f"constante de {nodo.op_type}")
            if attr.type in (AttributeProto.SPARSE_TENSOR, AttributeProto.SPARSE_TENSORS):
                problemas.append(f"tensor disperso no permitido en {nodo.op_type}")

    for init in g.initializer:
        problemas += _tensor_problemas(init, f"inicializador {init.name!r}")

    inicializados = {i.name for i in g.initializer}
    entradas = {e.name: e for e in g.input if e.name not in inicializados}
    if set(entradas) != set(ENTRADAS):
        problemas.append(f"las entradas deben ser {list(ENTRADAS)}, no {sorted(entradas)}")
    else:
        for nombre, e in entradas.items():
            tt = e.type.tensor_type
            if tt.elem_type != TensorProto.INT64:
                problemas.append(f"la entrada {nombre!r} debe ser int64")
            if len(tt.shape.dim) != 2:
                problemas.append(f"la entrada {nombre!r} debe tener forma [1, N]")
    salidas = [s.name for s in g.output]
    if salidas != [SALIDA]:
        problemas.append(f"la única salida debe ser {SALIDA!r}, no {salidas}")
    elif g.output[0].type.tensor_type.elem_type != TensorProto.FLOAT:
        problemas.append(f"la salida {SALIDA!r} debe ser float32")

    if not problemas:
        try:
            onnx.checker.check_model(modelo)
        except Exception as exc:
            problemas.append(f"el comprobador de ONNX lo rechaza: {str(exc).splitlines()[0][:200]}")

    return sorted(set(problemas))


def operadores_fuera_de_mcu(ruta: str | Path) -> list[str]:
    """Operadores del modelo que la futura categoría microcontrolador no admitiría."""
    modelo = onnx.load_model(str(ruta), load_external_data=False)
    return sorted({n.op_type for n in modelo.graph.node} - OPERADORES_MCU)
