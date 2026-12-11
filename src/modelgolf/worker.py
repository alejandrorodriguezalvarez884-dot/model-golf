"""Proceso aislado que ejecuta un modelo sobre una lista de textos.

Es autónomo a propósito: solo usa la biblioteca estándar, numpy y
onnxruntime, para poder copiarlo tal cual a un contenedor. No recibe nunca
las respuestas correctas: lee textos y escribe predicciones.

    python worker.py MODELO ENTRADAS.jsonl SALIDA.json MAX_SALIDA SEG_EJEMPLO
"""

from __future__ import annotations

import json
import os
import resource
import sys
import time

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402


def decodifica(sesion: "ort.InferenceSession", texto: str, max_salida: int) -> str | None:
    """Decodificación voraz byte a byte. None si la salida no es válida."""
    src = np.frombuffer(texto.encode("utf-8"), dtype=np.uint8).astype(np.int64)[None, :]
    prefijo = [0]
    for _ in range(max_salida):
        (logits,) = sesion.run(["logits"], {"src": src, "prefix": np.array([prefijo], dtype=np.int64)})
        if logits.shape != (1, 256):
            raise ValueError(f"logits con forma {logits.shape}, se esperaba (1, 256)")
        b = int(np.argmax(logits[0]))
        if b == 0:
            try:
                return bytes(prefijo[1:]).decode("utf-8")
            except UnicodeDecodeError:
                return None
        prefijo.append(b)
    return None  # no terminó dentro del tope


def main(argv: list[str]) -> int:
    modelo, entradas, salida, max_salida, seg_ejemplo = argv
    max_salida, seg_ejemplo = int(max_salida), float(seg_ejemplo)
    informe: dict = {"estado": "ok", "predicciones": {}}
    try:
        opciones = ort.SessionOptions()
        opciones.intra_op_num_threads = 1
        opciones.inter_op_num_threads = 1
        opciones.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opciones.log_severity_level = 3
        sesion = ort.InferenceSession(modelo, opciones, providers=["CPUExecutionProvider"])

        with open(entradas, encoding="utf-8") as f:
            filas = [json.loads(linea) for linea in f if linea.strip()]

        inicio = time.perf_counter()
        peor = 0.0
        for fila in filas:
            t0 = time.perf_counter()
            informe["predicciones"][fila["id"]] = decodifica(sesion, fila["text"], max_salida)
            dt = time.perf_counter() - t0
            peor = max(peor, dt)
            if dt > seg_ejemplo:
                informe["estado"] = "descalificado"
                informe["motivo"] = f"un ejemplo tardó {dt:.1f} s (máximo {seg_ejemplo:.0f} s)"
                break
        informe["segundos"] = time.perf_counter() - inicio
        informe["segundos_peor_ejemplo"] = peor
    except Exception as exc:
        informe["estado"] = "descalificado"
        informe["motivo"] = f"error al ejecutar el modelo: {type(exc).__name__}: {str(exc)[:300]}"

    pico = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    informe["pico_rss_bytes"] = pico if sys.platform == "darwin" else pico * 1024
    with open(salida, "w", encoding="utf-8") as f:
        json.dump(informe, f)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
