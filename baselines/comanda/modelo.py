"""Baseline del hoyo 1: transformer codificador-decodificador a nivel de byte.

Sin tokenizer: la entrada son los bytes de la comanda y la salida, los bytes
del pedido. La posición se codifica con senos y cosenos calculados dentro del
grafo, para no gastar bytes en una tabla. El embedding se comparte entre
entrada, salida y la proyección final.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def posiciones(n, d: int, device) -> torch.Tensor:
    pos = torch.arange(n, device=device, dtype=torch.float32).unsqueeze(1)
    frec = torch.exp(torch.arange(0, d, 2, device=device, dtype=torch.float32)
                     * (-math.log(10000.0) / d))
    return torch.cat([torch.sin(pos * frec), torch.cos(pos * frec)], dim=1)


class Atencion(nn.Module):
    def __init__(self, d: int, cabezas: int) -> None:
        super().__init__()
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.d, self.cabezas, self.lote_uno = d, cabezas, False
        self.escala = (d // cabezas) ** -0.5

    def forward(self, x, mem, mascara=None):
        # El lote se toma de la forma solo al entrenar; al exportar es siempre 1
        # y así el grafo ONNX no se llena de operaciones de forma.
        b = 1 if self.lote_uno else x.shape[0]
        d, h = self.d, self.cabezas
        q = self.q(x).reshape(b, -1, h, d // h).transpose(1, 2)
        k = self.k(mem).reshape(b, -1, h, d // h).transpose(1, 2)
        v = self.v(mem).reshape(b, -1, h, d // h).transpose(1, 2)
        a = torch.matmul(q, k.transpose(2, 3)) * self.escala
        if mascara is not None:
            a = a + mascara
        a = torch.softmax(a, dim=-1)
        return self.o(torch.matmul(a, v).transpose(1, 2).reshape(b, -1, d))


class Capa(nn.Module):
    def __init__(self, d: int, cabezas: int, ffn: int, cruzada: bool) -> None:
        super().__init__()
        self.n1, self.propia = nn.LayerNorm(d), Atencion(d, cabezas)
        self.cruzada = cruzada
        if cruzada:
            self.n2, self.cruz = nn.LayerNorm(d), Atencion(d, cabezas)
        self.n3 = nn.LayerNorm(d)
        self.f1, self.f2 = nn.Linear(d, ffn), nn.Linear(ffn, d)

    def forward(self, x, mascara_propia=None, mem=None, mascara_mem=None):
        y = self.n1(x)
        x = x + self.propia(y, y, mascara_propia)
        if self.cruzada:
            x = x + self.cruz(self.n2(x), mem, mascara_mem)
        return x + self.f2(F.relu(self.f1(self.n3(x))))


class Comandero(nn.Module):
    def __init__(self, d: int = 64, cabezas: int = 4, capas_enc: int = 2, capas_dec: int = 1,
                 ffn: int = 128, comparte: bool = False) -> None:
        super().__init__()
        self.config = dict(d=d, cabezas=cabezas, capas_enc=capas_enc, capas_dec=capas_dec, ffn=ffn,
                           comparte=comparte)
        # Con comparte=True hay una sola capa de codificador y una de decodificador
        # que se aplican varias veces: la profundidad cuesta tiempo, no bytes.
        self.pasadas_enc = capas_enc if comparte else 1
        self.pasadas_dec = capas_dec if comparte else 1
        if comparte:
            capas_enc = capas_dec = 1
        self.d = d
        self.emb = nn.Embedding(256, d)
        nn.init.normal_(self.emb.weight, std=d ** -0.5)
        self.enc = nn.ModuleList(Capa(d, cabezas, ffn, False) for _ in range(capas_enc))
        self.dec = nn.ModuleList(Capa(d, cabezas, ffn, True) for _ in range(capas_dec))
        self.n_enc, self.n_dec = nn.LayerNorm(d), nn.LayerNorm(d)
        self.sesgo = nn.Parameter(torch.zeros(256))

    def _entra(self, ids):
        return self.emb(ids) * math.sqrt(self.d) + posiciones(ids.shape[1], self.d, ids.device)

    def codifica(self, src, relleno=None):
        """relleno: [B, S] booleano, True donde hay relleno."""
        mascara = None if relleno is None else relleno[:, None, None, :].float() * -1e9
        x = self._entra(src)
        for _ in range(self.pasadas_enc):
            for capa in self.enc:
                x = capa(x, mascara)
        return self.n_enc(x), mascara

    def decodifica(self, prefix, mem, mascara_mem=None):
        t = prefix.shape[1]
        causal = torch.triu(torch.ones(t, t, device=prefix.device), diagonal=1) * -1e9
        x = self._entra(prefix)
        for _ in range(self.pasadas_dec):
            for capa in self.dec:
                x = capa(x, causal, mem, mascara_mem)
        return self.n_dec(x)

    def forward(self, src, prefix, relleno=None):
        """Logits de todas las posiciones del prefijo: [B, T, 256]."""
        mem, mascara = self.codifica(src, relleno)
        return torch.matmul(self.decodifica(prefix, mem, mascara), self.emb.weight.t()) + self.sesgo

    @torch.no_grad()
    def genera(self, src, relleno, max_salida: int = 128):
        """Decodificación voraz por lotes. Devuelve una lista de bytes."""
        mem, mascara = self.codifica(src, relleno)
        b = src.shape[0]
        prefix = torch.zeros(b, 1, dtype=torch.long, device=src.device)
        vivo = torch.ones(b, dtype=torch.bool, device=src.device)
        for _ in range(max_salida):
            h = self.decodifica(prefix, mem, mascara)[:, -1]
            sig = (torch.matmul(h, self.emb.weight.t()) + self.sesgo).argmax(-1)
            sig = torch.where(vivo, sig, torch.zeros_like(sig))
            vivo = vivo & (sig != 0)
            prefix = torch.cat([prefix, sig[:, None]], dim=1)
            if not vivo.any():
                break
        salidas = []
        for fila in prefix[:, 1:].tolist():
            salidas.append(bytes(fila[: fila.index(0)] if 0 in fila else fila))
        return salidas


class Rejilla(nn.Module):
    """Cuantización simulada: el peso se redondea a una rejilla de pocos bits con
    escala aprendida, y el gradiente pasa como si no se hubiera redondeado."""

    def __init__(self, w: torch.Tensor, bits: int) -> None:
        super().__init__()
        self.n = 2 ** (bits - 1) - 1
        # Escala inicial: la que menos error de redondeo deja (si los pesos ya
        # están en una rejilla, la recupera tal cual).
        w = w.detach()
        tope = float(w.abs().max()) or 1.0
        candidatas = [tope / self.n * f for f in torch.linspace(0.2, 1.0, 81).tolist()]
        errores = [float(((torch.clamp((w / e).round(), -self.n, self.n) * e - w) ** 2).sum())
                   for e in candidatas]
        self.log_escala = nn.Parameter(torch.tensor(math.log(candidatas[errores.index(min(errores))])))

    def forward(self, w):
        escala = self.log_escala.exp()
        x = torch.clamp(w / escala, -self.n, self.n)
        return (x + (x.round() - x).detach()) * escala


def matrices(modelo: "Comandero"):
    """Los módulos cuyas matrices de pesos se cuantizan."""
    return [m for m in modelo.modules() if isinstance(m, (nn.Linear, nn.Embedding))]


def pon_rejilla(modelo: "Comandero", bits: int) -> None:
    for m in matrices(modelo):
        nn.utils.parametrize.register_parametrization(m, "weight", Rejilla(m.weight, bits))


def fija_rejilla(modelo: "Comandero") -> None:
    """Deja los pesos ya redondeados como pesos normales."""
    for m in matrices(modelo):
        nn.utils.parametrize.remove_parametrizations(m, "weight", leave_parametrized=True)


class ParaExportar(nn.Module):
    """Envoltorio con el contrato del hoyo: (src, prefix) -> logits del siguiente byte."""

    def __init__(self, modelo: Comandero) -> None:
        super().__init__()
        self.m = modelo
        for modulo in modelo.modules():
            if isinstance(modulo, Atencion):
                modulo.lote_uno = True

    def forward(self, src, prefix):
        mem, _ = self.m.codifica(src)
        h = self.m.decodifica(prefix, mem)[:, -1]
        return torch.matmul(h, self.m.emb.weight.t()) + self.m.sesgo
