"""Conjuntos de datos del hoyo 1: generación reproducible y lectura.

    python -m modelgolf.holes.comanda.datos train --out data/comanda/train.jsonl
    python -m modelgolf.holes.comanda.datos dev   --out data/comanda/dev.jsonl
    python -m modelgolf.holes.comanda.datos test  --semilla-en ../../private/comanda/semilla.txt \\
        --excluir data/comanda/train.jsonl --out ../../private/comanda/test_sintetico.jsonl
    python -m modelgolf.holes.comanda.datos salvajes ../../private/comanda/salvajes_*.tsv \\
        --oculto ../../private/comanda/test_salvaje.jsonl --muestra data/comanda/salvajes_muestra.jsonl
    python -m modelgolf.holes.comanda.datos stats data/comanda/train.jsonl

Cada línea es un objeto JSON con `id`, `text`, `target` y `tags`. Los datos
generados llevan además `target_en_orden`: el mismo pedido con las líneas en
el orden en que se piden, más fácil de aprender que el orden alfabético.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Iterable

from modelgolf.rng import Rng

from .canon import formatea, parse
from .generador import GENERADOR_VERSION, MAX_BYTES_ENTRADA, MAX_BYTES_SALIDA, genera

SEMILLA_TRAIN = f"comanda-train-v{GENERADOR_VERSION}"
SEMILLA_DEV = f"comanda-dev-v{GENERADOR_VERSION}"
N_TRAIN = 100_000
N_DEV = 2_000
N_TEST = 2_000


def genera_conjunto(semilla: str, n: int, prefijo: str,
                    excluir: Iterable[str] = ()) -> list[dict]:
    """n comandas con textos distintos entre sí y distintos de los excluidos."""
    vistos = set(excluir)
    rng = Rng(semilla)
    filas: list[dict] = []
    while len(filas) < n:
        ej = genera(rng)
        if ej.texto in vistos:
            continue
        vistos.add(ej.texto)
        filas.append({"id": f"{prefijo}-{len(filas):06d}", "text": ej.texto,
                      "target": ej.objetivo, "target_en_orden": ej.en_orden,
                      "tags": list(ej.tags)})
    return filas


def reparte_salvajes(rutas_tsv: Iterable[str | Path], cada: int = 6) -> tuple[list[dict], list[dict]]:
    """Lee comandas escritas a mano (texto<TAB>pedido) y separa una muestra pública.

    Devuelve (ocultas, muestra): una de cada `cada` va a la muestra.
    """
    ocultas: list[dict] = []
    muestra: list[dict] = []
    vistos: set[str] = set()
    i = 0
    for ruta in sorted(str(r) for r in rutas_tsv):
        for linea in Path(ruta).read_text(encoding="utf-8").splitlines():
            if not linea.strip():
                continue
            texto, objetivo = linea.split("\t")
            objetivo = formatea(parse(objetivo))
            if texto in vistos:
                raise ValueError(f"comanda repetida: {texto!r}")
            if len(texto.encode("utf-8")) > MAX_BYTES_ENTRADA or len(objetivo) > MAX_BYTES_SALIDA:
                raise ValueError(f"comanda fuera de límites: {texto!r}")
            vistos.add(texto)
            destino, prefijo = (muestra, "muestra") if i % cada == cada - 1 else (ocultas, "salvaje")
            destino.append({"id": f"{prefijo}-{len(destino):04d}", "text": texto,
                            "target": objetivo, "tags": ["salvaje"]})
            i += 1
    return ocultas, muestra


def lee(ruta: str | Path) -> list[dict]:
    with open(ruta, encoding="utf-8") as f:
        return [json.loads(linea) for linea in f if linea.strip()]


def escribe(filas: list[dict], ruta: str | Path) -> None:
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as f:
        for fila in filas:
            f.write(json.dumps(fila, ensure_ascii=False) + "\n")


def estadisticas(filas: list[dict]) -> dict:
    n = len(filas)
    tags = Counter(t for f in filas for t in f.get("tags", ()))
    lineas = Counter(f["target"].count("|") + 1 if f["target"] else 0 for f in filas)
    largo = sorted(len(f["text"].encode("utf-8")) for f in filas)
    return {
        "n": n,
        "bytes_entrada": {"mediana": largo[n // 2], "p95": largo[int(n * 0.95)], "max": largo[-1]},
        "bytes_salida_max": max(len(f["target"]) for f in filas),
        "lineas_por_pedido": {str(k): round(v / n, 3) for k, v in sorted(lineas.items())},
        "sin_fenomenos": round(sum(1 for f in filas if not f.get("tags")) / n, 3),
        "fenomenos": {t: round(c / n, 3) for t, c in tags.most_common()},
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nombre, n in (("train", N_TRAIN), ("dev", N_DEV), ("test", N_TEST)):
        p = sub.add_parser(nombre)
        p.add_argument("--n", type=int, default=n)
        p.add_argument("--out", required=True)
        if nombre == "test":
            p.add_argument("--semilla-en", required=True, help="fichero con la semilla secreta")
            p.add_argument("--excluir", action="append", default=[],
                           help="JSONL cuyos textos no pueden aparecer en el test")
        else:
            p.add_argument("--semilla", default=SEMILLA_TRAIN if nombre == "train" else SEMILLA_DEV)
    p = sub.add_parser("salvajes")
    p.add_argument("tsv", nargs="+")
    p.add_argument("--oculto", required=True)
    p.add_argument("--muestra", required=True)
    p = sub.add_parser("stats")
    p.add_argument("ruta")
    args = ap.parse_args(argv)

    if args.cmd == "stats":
        print(json.dumps(estadisticas(lee(args.ruta)), ensure_ascii=False, indent=2))
        return
    if args.cmd == "salvajes":
        ocultas, muestra = reparte_salvajes(args.tsv)
        escribe(ocultas, args.oculto)
        escribe(muestra, args.muestra)
        print(f"{len(ocultas)} ocultas -> {args.oculto}; {len(muestra)} de muestra -> {args.muestra}")
        return
    if args.cmd == "test":
        semilla = Path(args.semilla_en).read_text(encoding="utf-8").strip()
        excluir = {f["text"] for ruta in args.excluir for f in lee(ruta)}
        filas = genera_conjunto(semilla, args.n, "test", excluir)
    else:
        filas = genera_conjunto(args.semilla, args.n, args.cmd)
    escribe(filas, args.out)
    print(f"{len(filas)} comandas -> {args.out}")


if __name__ == "__main__":
    main()
