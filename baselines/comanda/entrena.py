"""Entrena un baseline del hoyo 1 en un portátil (CPU o MPS).

    uv run python baselines/comanda/entrena.py --nombre mediano --d 64 --capas-enc 2 --capas-dec 1

Los datos salen del generador público: el train oficial más comandas de otras
semillas, que las reglas permiten. Guarda el mejor punto en
baselines/comanda/pesos/<nombre>.pt según el acierto exacto en dev.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from modelo import Comandero, pon_rejilla  # noqa: E402

from modelgolf.holes.comanda.canon import acierta  # noqa: E402
from modelgolf.holes.comanda.datos import SEMILLA_DEV, SEMILLA_TRAIN, genera_conjunto  # noqa: E402

AQUI = Path(__file__).parent


def tensores(filas: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
    """src [N, 256] y tgt [N, 130] en uint8, rellenos con 0 (tgt = 0 + bytes + 0)."""
    src = torch.zeros(len(filas), 256, dtype=torch.uint8)
    tgt = torch.zeros(len(filas), 130, dtype=torch.uint8)
    for i, f in enumerate(filas):
        s, t = f["text"].encode("utf-8"), f.get("target_en_orden", f["target"]).encode("utf-8")
        src[i, : len(s)] = torch.frombuffer(bytearray(s), dtype=torch.uint8)
        if t:
            tgt[i, 1 : 1 + len(t)] = torch.frombuffer(bytearray(t), dtype=torch.uint8)
    return src, tgt


def lote(src, tgt, idx, device):
    s, t = src[idx], tgt[idx]
    s = s[:, : int((s != 0).sum(1).max())].long().to(device)
    largo = (t != 0).sum(1) + 2  # inicio + bytes + fin
    t = t[:, : int(largo.max())].long().to(device)
    return s, t, largo.to(device)


@torch.no_grad()
def acierto_exacto(modelo, filas, src, device, tam=250) -> float:
    modelo.eval()
    ok = 0
    for i in range(0, len(filas), tam):
        s = src[i : i + tam]
        s = s[:, : int((s != 0).sum(1).max())].long().to(device)
        for fila, salida in zip(filas[i : i + tam], modelo.genera(s, s == 0)):
            ok += acierta(salida.decode("utf-8", errors="replace"), fila["target"])
    modelo.train()
    return ok / len(filas)


def guarda(modelo, bits, datos, destino) -> None:
    """Guarda siempre un Comandero normal; si se afinó con rejilla, con los pesos ya redondeados."""
    estado = {}
    for clave, valor in modelo.state_dict().items():
        if ".parametrizations.weight.original" in clave:
            modulo = modelo.get_submodule(clave.split(".parametrizations.")[0])
            estado[clave.replace(".parametrizations.weight.original", ".weight")] = modulo.weight.detach().cpu()
        elif ".parametrizations." not in clave:
            estado[clave] = valor.detach().cpu()
    torch.save({"config": modelo.config, "estado": estado, "bits": bits, **datos}, destino)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nombre", required=True)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--cabezas", type=int, default=4)
    ap.add_argument("--capas-enc", type=int, default=2)
    ap.add_argument("--capas-dec", type=int, default=1)
    ap.add_argument("--ffn", type=int, default=128)
    ap.add_argument("--comparte", action="store_true", help="una capa aplicada varias veces")
    ap.add_argument("--desde", help="punto de partida en pesos/<nombre>.pt (usa su arquitectura)")
    ap.add_argument("--bits", type=int, default=0, help="afina con pesos de tan pocos bits (4 u 8)")
    ap.add_argument("--calentamiento", type=int, default=1000)
    ap.add_argument("--pasos", type=int, default=20000)
    ap.add_argument("--lote", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--ejemplos", type=int, default=400_000)
    ap.add_argument("--cada", type=int, default=2000, help="pasos entre evaluaciones")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--semilla", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.semilla)
    device = torch.device(args.device)

    t0 = time.time()
    dev = genera_conjunto(SEMILLA_DEV, 2000, "dev")
    textos_dev = {f["text"] for f in dev}
    # Por tandas, para no tener millones de filas en memoria a la vez.
    trozos, total, tanda = [], 0, 0
    while total < args.ejemplos:
        semilla = SEMILLA_TRAIN if tanda == 0 else f"comanda-baseline-extra-{tanda}"
        filas = genera_conjunto(semilla, min(100_000, args.ejemplos - total), "x")
        total += len(filas)
        tanda += 1
        trozos.append(tensores([f for f in filas if f["text"] not in textos_dev]))
    src = torch.cat([a for a, _ in trozos])
    tgt = torch.cat([b for _, b in trozos])
    del trozos, filas
    src_dev, _ = tensores(dev)
    print(f"{len(src)} comandas de entrenamiento en {time.time() - t0:.0f} s", flush=True)

    if args.desde:
        punto = torch.load(AQUI / "pesos" / f"{args.desde}.pt", map_location="cpu")
        modelo = Comandero(**punto["config"])
        modelo.load_state_dict(punto["estado"])
    else:
        modelo = Comandero(args.d, args.cabezas, args.capas_enc, args.capas_dec, args.ffn,
                           args.comparte)
    if args.bits:
        pon_rejilla(modelo, args.bits)
    modelo = modelo.to(device)
    n = sum(p.numel() for p in modelo.parameters())
    print(f"{args.nombre}: {n} parámetros, {device}", flush=True)

    opt = torch.optim.AdamW(modelo.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    calentamiento = args.calentamiento
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda p: min(
        (p + 1) / calentamiento,
        0.5 * (1 + math.cos(math.pi * min(1.0, (p - calentamiento) / max(1, args.pasos - calentamiento))))))

    gen = torch.Generator().manual_seed(args.semilla)
    # Lotes de comandas de longitud parecida: menos relleno, pasos mucho más rápidos.
    por_largo = torch.argsort((src != 0).sum(1) + torch.rand(len(src), generator=gen))
    mejor, registro = -1.0, []
    destino = AQUI / "pesos" / f"{args.nombre}.pt"
    destino.parent.mkdir(exist_ok=True)
    t0, perdida_media = time.time(), 0.0
    for paso in range(1, args.pasos + 1):
        inicio = int(torch.randint(0, len(src) - args.lote, (1,), generator=gen))
        idx = por_largo[inicio : inicio + args.lote]
        s, t, largo = lote(src, tgt, idx, device)
        logits = modelo(s, t[:, :-1], s == 0)
        pos = torch.arange(1, t.shape[1], device=device)[None, :]
        valido = pos < largo[:, None]
        perdida = F.cross_entropy(logits[valido], t[:, 1:][valido])
        opt.zero_grad(set_to_none=True)
        perdida.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        opt.step()
        plan.step()
        perdida_media += perdida.item() if paso % 50 == 0 else 0.0
        if paso % args.cada == 0 or paso == args.pasos:
            ac = acierto_exacto(modelo, dev[:1000], src_dev[:1000], device)
            registro.append({"paso": paso, "perdida": round(perdida_media / (args.cada / 50), 4),
                             "acierto_dev": ac, "minutos": round((time.time() - t0) / 60, 1)})
            print(json.dumps(registro[-1]), flush=True)
            perdida_media = 0.0
            if ac > mejor:
                mejor = ac
                guarda(modelo, args.bits, {"acierto_dev": ac, "paso": paso, "parametros": n}, destino)
    (destino.with_suffix(".json")).write_text(json.dumps(
        {"config": modelo.config, "parametros": n, "mejor_acierto_dev": mejor, "args": vars(args),
         "registro": registro}, indent=2))
    print(f"mejor acierto en dev: {mejor:.4f} -> pesos/{destino.name}", flush=True)


if __name__ == "__main__":
    main()
