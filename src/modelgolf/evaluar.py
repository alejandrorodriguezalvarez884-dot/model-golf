"""Evalúa un envío: valida, ejecuta aislado, mide tamaño y calidad.

    python -m modelgolf.evaluar submissions/comanda/mi-modelo --test data/comanda/dev.jsonl

Un envío es una carpeta con `model.onnx` y `meta.json`. El resultado es un
JSON con el tamaño, el acierto (total, por parte del test y por fenómeno),
el tiempo y si entra en el ranking.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .hoyo import Hoyo, hoyo
from .validador import operadores_fuera_de_mcu, valida_modelo

HARNESS_VERSION = 1
CATEGORIAS = ("trained", "hand-coded")
TRACKS = ("open", "mcu")
IMAGEN_DOCKER = "modelgolf-runner:1"
MARGEN_ARRANQUE = 60.0  # segundos extra para cargar el runtime y el modelo

_WORKER = Path(__file__).with_name("worker.py")


def lee_meta(carpeta: Path) -> tuple[dict, list[str]]:
    ruta = carpeta / "meta.json"
    try:
        meta = json.loads(ruta.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}, ["falta meta.json o no es JSON válido"]
    if not isinstance(meta, dict):
        return {}, ["meta.json debe ser un objeto"]
    problemas = []
    for campo, maximo in (("nombre", 60), ("autor", 60), ("hoyo", 30)):
        valor = meta.get(campo)
        if not isinstance(valor, str) or not 0 < len(valor) <= maximo:
            problemas.append(f"meta.json: {campo!r} debe ser un texto de 1 a {maximo} caracteres")
    if meta.get("categoria") not in CATEGORIAS:
        problemas.append(f"meta.json: 'categoria' debe ser una de {list(CATEGORIAS)}")
    meta.setdefault("track", "open")
    if meta["track"] not in TRACKS:
        problemas.append(f"meta.json: 'track' debe ser una de {list(TRACKS)}")
    descripcion = meta.setdefault("descripcion", "")
    if not isinstance(descripcion, str) or len(descripcion) > 280:
        problemas.append("meta.json: 'descripcion' debe ser un texto de hasta 280 caracteres")
    return meta, problemas


def _perfil_sandbox(carpeta_trabajo: str) -> str:
    return (
        "(version 1)(allow default)(deny network*)(deny file-write*)"
        f'(allow file-write* (subpath "{carpeta_trabajo}"))'
        '(allow file-write-data (literal "/dev/null"))'
    )


def ejecuta(modelo: Path, filas: list[dict], h: Hoyo, aislamiento: str = "proceso") -> dict:
    """Lanza el worker aislado y devuelve su informe (predicciones incluidas)."""
    with tempfile.TemporaryDirectory(prefix="modelgolf-") as tmp:
        tmp = os.path.realpath(tmp)
        entradas, salida = Path(tmp, "entradas.jsonl"), Path(tmp, "salida.json")
        with open(entradas, "w", encoding="utf-8") as f:
            for fila in filas:
                f.write(json.dumps({"id": fila["id"], "text": fila["text"]}, ensure_ascii=False) + "\n")
        args = [str(h.max_bytes_salida), str(h.segundos_ejemplo)]

        if aislamiento == "docker":
            cmd = [
                "docker", "run", "--rm", "--network", "none", "--read-only", "--cpus", "1",
                "--memory", str(h.memoria_bytes), "--memory-swap", str(h.memoria_bytes),
                "--pids-limit", "64", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                "-v", f"{modelo.resolve()}:/in/model.onnx:ro", "-v", f"{tmp}:/work",
                IMAGEN_DOCKER, "/in/model.onnx", "/work/entradas.jsonl", "/work/salida.json", *args,
            ]
        elif aislamiento == "proceso":
            cmd = [sys.executable, "-I", str(_WORKER), str(modelo.resolve()), str(entradas),
                   str(salida), *args]
            if sys.platform == "darwin" and shutil.which("sandbox-exec"):
                cmd = ["sandbox-exec", "-p", _perfil_sandbox(tmp), *cmd]
        else:
            raise ValueError(f"aislamiento desconocido: {aislamiento!r}")

        entorno = {"PATH": os.environ.get("PATH", ""), "HOME": tmp, "TMPDIR": tmp}
        try:
            proc = subprocess.run(cmd, env=entorno, cwd=tmp, capture_output=True, text=True,
                                  timeout=h.segundos_total + MARGEN_ARRANQUE)
        except subprocess.TimeoutExpired:
            return {"estado": "descalificado", "predicciones": {},
                    "motivo": f"superó el tiempo total de {h.segundos_total:.0f} s"}
        if not salida.is_file():
            cola = (proc.stderr or "").strip().splitlines()[-1:] or ["sin salida"]
            return {"estado": "descalificado", "predicciones": {},
                    "motivo": f"el proceso terminó sin resultado (código {proc.returncode}): {cola[0][:200]}"}
        return json.loads(salida.read_text(encoding="utf-8"))


def _parte(fila: dict) -> str:
    return "salvaje" if "salvaje" in fila.get("tags", ()) else "sintetico"


def puntua(filas: list[dict], predicciones: dict, h: Hoyo) -> dict:
    grupos: dict[str, list[bool]] = defaultdict(list)
    for fila in filas:
        pred = predicciones.get(fila["id"])
        ok = pred is not None and h.acierta(pred, fila["target"])
        grupos["total"].append(ok)
        grupos["parte:" + _parte(fila)].append(ok)
        for tag in fila.get("tags", ()):
            if tag != "salvaje":
                grupos["fenomeno:" + tag].append(ok)
        if not fila.get("tags"):
            grupos["fenomeno:ninguno"].append(ok)

    def resumen(prefijo: str) -> dict:
        return {k.split(":", 1)[1]: {"n": len(v), "acierto": round(sum(v) / len(v), 4)}
                for k, v in sorted(grupos.items()) if k.startswith(prefijo)}

    total = grupos["total"]
    return {
        "total": len(total),
        "aciertos": sum(total),
        "acierto": round(sum(total) / len(total), 4) if total else 0.0,
        "invalidas": sum(1 for f in filas if predicciones.get(f["id"]) is None),
        "por_parte": resumen("parte:"),
        "por_fenomeno": resumen("fenomeno:"),
    }


def evalua(carpeta: str | Path, ruta_test: str | Path, aislamiento: str = "proceso") -> dict:
    carpeta = Path(carpeta)
    modelo = carpeta / "model.onnx"
    meta, problemas = lee_meta(carpeta)
    resultado: dict = {
        "envio": carpeta.name,
        "nombre": meta.get("nombre", carpeta.name),
        "autor": meta.get("autor", ""),
        "descripcion": meta.get("descripcion", ""),
        "categoria": meta.get("categoria", ""),
        "track": meta.get("track", "open"),
        "hoyo": meta.get("hoyo", ""),
        "harness": HARNESS_VERSION,
        "test": Path(ruta_test).name,
        "fecha": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "estado": "ok",
        "pasa": False,
    }

    def descalifica(motivos: list[str]) -> dict:
        resultado.update(estado="descalificado", motivo="; ".join(motivos), pasa=False)
        return resultado

    if problemas:
        return descalifica(problemas)
    try:
        h = hoyo(meta["hoyo"])
    except KeyError as exc:
        return descalifica([str(exc.args[0])])
    resultado.update(umbral=h.umbral, tope_bytes=h.tope_bytes)

    if modelo.is_file():
        resultado["bytes"] = os.path.getsize(modelo)
        resultado["sha256"] = hashlib.sha256(modelo.read_bytes()).hexdigest()
    problemas = valida_modelo(modelo, h.tope_bytes)
    if problemas:
        return descalifica(problemas)
    resultado["fuera_de_mcu"] = operadores_fuera_de_mcu(modelo)

    with open(ruta_test, encoding="utf-8") as f:
        filas = [json.loads(linea) for linea in f if linea.strip()]
    for fila in filas:
        if len(fila["text"].encode("utf-8")) > h.max_bytes_entrada:
            raise ValueError(f"el test tiene una entrada demasiado larga: {fila['id']}")

    informe = ejecuta(modelo, filas, h, aislamiento)
    resultado["aislamiento"] = aislamiento
    for clave in ("segundos", "segundos_peor_ejemplo", "pico_rss_bytes"):
        if clave in informe:
            resultado[clave] = round(informe[clave], 3) if isinstance(informe[clave], float) else informe[clave]
    if informe["estado"] != "ok":
        return descalifica([informe.get("motivo", "fallo al ejecutar")])
    if informe.get("segundos", 0.0) > h.segundos_total:
        return descalifica([f"tardó {informe['segundos']:.0f} s (máximo {h.segundos_total:.0f} s)"])
    if informe.get("pico_rss_bytes", 0) > h.memoria_bytes:
        return descalifica([f"usó {informe['pico_rss_bytes'] >> 20} MB de memoria "
                            f"(máximo {h.memoria_bytes >> 20} MB)"])

    resultado.update(puntua(filas, informe["predicciones"], h))
    resultado["pasa"] = resultado["acierto"] >= h.umbral
    return resultado


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("envio", help="carpeta con model.onnx y meta.json")
    ap.add_argument("--test", required=True, help="JSONL con id, text, target y tags")
    ap.add_argument("--out", help="fichero JSON donde guardar el resultado")
    ap.add_argument("--aislamiento", choices=("proceso", "docker"), default="proceso")
    args = ap.parse_args(argv)

    r = evalua(args.envio, args.test, args.aislamiento)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"{r['nombre']}  [{r.get('categoria', '?')}]")
    if "bytes" in r:
        print(f"  tamaño   {r['bytes']:>9,} bytes".replace(",", "."))
    if r["estado"] != "ok":
        print(f"  DESCALIFICADO: {r['motivo']}")
        sys.exit(1)
    print(f"  acierto  {r['acierto']:.2%}  ({r['aciertos']}/{r['total']}, {r['invalidas']} inválidas)")
    for parte, d in r["por_parte"].items():
        print(f"    {parte:<10} {d['acierto']:.2%}  (n={d['n']})")
    print(f"  tiempo   {r['segundos']:.1f} s   memoria {r['pico_rss_bytes'] >> 20} MB")
    print(f"  {'PASA' if r['pasa'] else 'NO PASA'} el umbral del {r['umbral']:.0%}")


if __name__ == "__main__":
    main()
