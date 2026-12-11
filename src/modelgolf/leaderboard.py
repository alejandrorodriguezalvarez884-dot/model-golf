"""Genera el leaderboard estático a partir de results/<hoyo>/*.json.

    python -m modelgolf.leaderboard [--results results] [--out site] [--repo URL]

Solo usa la biblioteca estándar. Todo texto que viene de un envío (nombre,
autor, descripción) se escapa: el meta.json lo escribe el participante.
"""

from __future__ import annotations

import argparse
import json
import math
from html import escape
from pathlib import Path

from .hoyo import Hoyo, hoyo

# Lo que la página cuenta de cada hoyo y no está en su definición técnica.
FICHAS = {
    "comanda": {
        "numero": 1,
        "tarea": "Convertir lo que dice un cliente en un bar, en castellano coloquial, "
        "en un pedido estructurado. Con jerga, erratas y cambios de opinión a mitad de frase.",
        "entrada": "ponme dos cañas y un cortado, bueno no, mejor que sean tres cañas",
        "salida": "3 cana|1 cortado",
    }
}


def miles(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.1f}".replace(".", ",") + " %"


def tamano(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.0f} KB"
    return f"{n / 1024 / 1024:.0f} MB".replace(".", ",")


def lee_resultados(carpeta: Path) -> list[dict]:
    resultados = []
    for ruta in sorted(carpeta.glob("*.json")):
        r = json.loads(ruta.read_text(encoding="utf-8"))
        r.setdefault("envio", ruta.stem)
        resultados.append(r)
    return resultados


def pasa(r: dict, h: Hoyo) -> bool:
    """Se decide con las reglas vigentes, no con lo que guardó la evaluación."""
    return (
        r.get("estado") == "ok"
        and r.get("bytes", h.tope_bytes + 1) <= h.tope_bytes
        and r.get("acierto", 0.0) >= h.umbral
    )


def clasifica(resultados: list[dict], h: Hoyo) -> tuple[list[dict], list[dict], list[dict]]:
    """(ranking, fuera del ranking, descalificados), cada lista ya ordenada."""
    validos = [r for r in resultados if r.get("estado") == "ok"]
    dentro = [r for r in validos if pasa(r, h)]
    fuera = [r for r in validos if not pasa(r, h)]
    desc = [r for r in resultados if r.get("estado") != "ok"]
    dentro.sort(key=lambda r: (r["bytes"], -r["acierto"], r.get("fecha", ""), r["envio"]))
    fuera.sort(key=lambda r: (-r["acierto"], r["bytes"], r["envio"]))
    desc.sort(key=lambda r: r["envio"])
    return dentro, fuera, desc


# --- HTML ---------------------------------------------------------------

CSS = """
:root {
  /* Marcador deportivo sobrio: una columna, cifras en monoespaciada, verde de calle como único acento. */
  --fondo: #f3f6f2; --panel: #ffffff; --tinta: #15201a; --tenue: #5a6a60;
  --linea: #d3dbd4; --acento: #1b7748; --fuera: #9a5a1f;
  --cuerpo: "Avenir Next", "Segoe UI", system-ui, sans-serif;
  --cifras: ui-monospace, "SF Mono", "Cascadia Mono", Menlo, Consolas, monospace;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --fondo: #0f1512; --panel: #161e1a; --tinta: #e5ece7; --tenue: #93a299;
    --linea: #2b362f; --acento: #62d096; --fuera: #e0a060; color-scheme: dark;
  }
}
:root[data-theme="dark"] {
  --fondo: #0f1512; --panel: #161e1a; --tinta: #e5ece7; --tenue: #93a299;
  --linea: #2b362f; --acento: #62d096; --fuera: #e0a060; color-scheme: dark;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--fondo); color: var(--tinta); font: 16px/1.55 var(--cuerpo); }
main { max-width: 60rem; margin: 0 auto; padding: 2.5rem 1.25rem 4rem; display: grid; gap: 2.5rem; }
h1, h2, h3 { margin: 0; line-height: 1.15; text-wrap: balance; }
h1 { font-size: 2.4rem; letter-spacing: -0.02em; }
h2 { font-size: 1.5rem; }
h3 { font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--tenue); font-weight: 600; }
p { margin: 0; max-width: 65ch; }
a { color: var(--acento); }
a:focus-visible { outline: 2px solid var(--acento); outline-offset: 2px; }
header, section, .bloque { display: grid; gap: 0.9rem; }
.lema { font-size: 1.15rem; color: var(--tenue); }
.num { font-family: var(--cifras); font-variant-numeric: tabular-nums; }
.cifras { display: flex; flex-wrap: wrap; gap: 0.75rem; }
.cifra { background: var(--panel); border: 1px solid var(--linea); border-radius: 6px; padding: 0.7rem 1rem; display: grid; gap: 0.15rem; min-width: 9rem; }
.cifra b { font: 600 1.35rem var(--cifras); }
.cifra span { font-size: 0.8rem; color: var(--tenue); }
.ejemplo { background: var(--panel); border: 1px solid var(--linea); border-left: 3px solid var(--acento); border-radius: 6px; padding: 0.9rem 1rem; display: grid; gap: 0.5rem; }
.ejemplo div { display: grid; gap: 0.1rem; }
.ejemplo code { font: 0.95rem var(--cifras); overflow-wrap: anywhere; }
.tabla { overflow-x: auto; background: var(--panel); border: 1px solid var(--linea); border-radius: 6px; }
table { border-collapse: collapse; width: 100%; min-width: 38rem; }
th, td { padding: 0.6rem 0.8rem; text-align: left; border-bottom: 1px solid var(--linea); vertical-align: top; }
tr:last-child td { border-bottom: 0; }
th { font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--tenue); font-weight: 600; }
td.num, th.num { text-align: right; white-space: nowrap; }
td small { display: block; color: var(--tenue); max-width: 34ch; }
.puesto { font: 700 1.1rem var(--cifras); color: var(--acento); }
.fuera .puesto { color: var(--tenue); font-weight: 400; }
.pill { display: inline-block; font-size: 0.72rem; border: 1px solid var(--linea); border-radius: 999px; padding: 0.05rem 0.5rem; color: var(--tenue); white-space: nowrap; }
.vacio { padding: 1rem; color: var(--tenue); }
.grafico { background: var(--panel); border: 1px solid var(--linea); border-radius: 6px; padding: 0.75rem; overflow-x: auto; }
svg { display: block; width: 100%; min-width: 30rem; height: auto; font: 12px var(--cuerpo); }
svg .eje { stroke: var(--linea); }
svg .rejilla { stroke: var(--linea); stroke-dasharray: 2 4; }
svg .umbral { stroke: var(--acento); stroke-dasharray: 6 4; }
svg .tope { stroke: var(--fuera); stroke-dasharray: 6 4; }
svg text { fill: var(--tenue); }
svg text.nombre { fill: var(--tinta); }
svg .dentro { fill: var(--acento); }
svg .no { fill: var(--panel); stroke: var(--tenue); stroke-width: 1.5; }
ol, ul { margin: 0; padding-left: 1.2rem; max-width: 65ch; display: grid; gap: 0.35rem; }
footer { color: var(--tenue); font-size: 0.85rem; border-top: 1px solid var(--linea); padding-top: 1rem; }
@media (max-width: 30rem) { h1 { font-size: 1.9rem; } }
"""


def _fila(r: dict, puesto: str, clase: str) -> str:
    partes = r.get("por_parte", {})
    return (
        f'<tr class="{clase}"><td class="puesto">{puesto}</td>'
        f"<td><strong>{escape(str(r.get('nombre', r['envio'])))}</strong>"
        f"<small>{escape(str(r.get('descripcion', '')))}</small>"
        f"<small>de {escape(str(r.get('autor', 'anónimo')))}</small></td>"
        f'<td><span class="pill">{escape(str(r.get("categoria", "")))}</span></td>'
        f'<td class="num">{miles(r["bytes"])}</td>'
        f'<td class="num">{pct(r["acierto"])}</td>'
        f'<td class="num">{pct(partes.get("sintetico", {}).get("acierto"))}</td>'
        f'<td class="num">{pct(partes.get("salvaje", {}).get("acierto"))}</td>'
        f'<td class="num">{r.get("segundos", 0):.0f} s</td></tr>'
    )


CABECERA = (
    '<thead><tr><th></th><th>Modelo</th><th>Categoría</th><th class="num">Bytes</th>'
    '<th class="num">Acierto</th><th class="num">Sintético</th><th class="num">Salvaje</th>'
    '<th class="num">Tiempo</th></tr></thead>'
)


def _tabla(filas: list[str], vacio: str) -> str:
    if not filas:
        return f'<div class="tabla"><p class="vacio">{vacio}</p></div>'
    return f'<div class="tabla"><table>{CABECERA}<tbody>{"".join(filas)}</tbody></table></div>'


def grafico(dentro: list[dict], fuera: list[dict], h: Hoyo) -> str:
    """Bytes (escala logarítmica) frente a acierto, con umbral y tope."""
    puntos = [(r, True) for r in dentro] + [(r, False) for r in fuera]
    if not puntos:
        return ""
    ancho, alto, izq, der, arr, aba = 720, 340, 48, 16, 16, 40
    x0 = math.log2(min(256, min(r["bytes"] for r, _ in puntos)))
    x1 = math.log2(h.tope_bytes) + 0.4

    def px(b: float) -> float:
        return izq + (math.log2(b) - x0) / (x1 - x0) * (ancho - izq - der)

    def py(a: float) -> float:
        return arr + (1 - a) * (alto - arr - aba)

    s = [f'<svg viewBox="0 0 {ancho} {alto}" role="img" aria-label="Tamaño frente a acierto">']
    for a in (0, 0.25, 0.5, 0.75, 1):
        s.append(f'<line class="rejilla" x1="{izq}" x2="{ancho - der}" y1="{py(a):.1f}" y2="{py(a):.1f}"/>')
        s.append(f'<text x="{izq - 6}" y="{py(a) + 4:.1f}" text-anchor="end">{a:.0%}</text>')
    b = 2 ** math.ceil(x0)
    while b <= h.tope_bytes:
        if math.log2(b) % 2 == 0:
            s.append(f'<text x="{px(b):.1f}" y="{alto - aba + 16}" text-anchor="middle">{tamano(b)}</text>')
            s.append(f'<line class="eje" x1="{px(b):.1f}" x2="{px(b):.1f}" y1="{alto - aba}" y2="{alto - aba + 4}"/>')
        b *= 2
    s.append(f'<line class="eje" x1="{izq}" x2="{ancho - der}" y1="{alto - aba}" y2="{alto - aba}"/>')
    s.append(f'<text x="{(izq + ancho - der) / 2}" y="{alto - 6}" text-anchor="middle">tamaño del model.onnx (escala logarítmica)</text>')
    yu, xt = py(h.umbral), px(h.tope_bytes)
    s.append(f'<line class="umbral" x1="{izq}" x2="{ancho - der}" y1="{yu:.1f}" y2="{yu:.1f}"/>')
    s.append(f'<text x="{izq + 6}" y="{yu - 6:.1f}">umbral {h.umbral:.0%}</text>')
    s.append(f'<line class="tope" x1="{xt:.1f}" x2="{xt:.1f}" y1="{arr}" y2="{alto - aba}"/>')
    s.append(f'<text x="{xt - 6:.1f}" y="{alto - aba - 8}" text-anchor="end">tope {tamano(h.tope_bytes)}</text>')
    for r, ok in sorted(puntos, key=lambda p: p[0]["bytes"]):
        x, y = px(r["bytes"]), py(r["acierto"])
        nombre = escape(str(r.get("nombre", r["envio"])))
        a_la_izq = x > ancho * 0.72
        s.append(f'<circle class="{"dentro" if ok else "no"}" cx="{x:.1f}" cy="{y:.1f}" r="5"/>')
        s.append(
            f'<text class="nombre" x="{x + (-9 if a_la_izq else 9):.1f}" y="{y - 8:.1f}"'
            f'{" text-anchor=" + chr(34) + "end" + chr(34) if a_la_izq else ""}>{nombre}</text>'
        )
    s.append("</svg>")
    return f'<div class="grafico">{"".join(s)}</div>'


def seccion(h: Hoyo, resultados: list[dict]) -> str:
    ficha = FICHAS.get(h.id, {})
    dentro, fuera, desc = clasifica(resultados, h)
    par = f"{miles(dentro[0]['bytes'])} bytes" if dentro else "sin marca"
    s = [f'<section id="{escape(h.id)}">']
    s.append(f"<h3>Hoyo {ficha.get('numero', '')}</h3><h2>{escape(h.titulo)}</h2>")
    if ficha:
        s.append(f"<p>{escape(ficha['tarea'])}</p>")
        s.append(
            '<div class="ejemplo">'
            f"<div><h3>Entra</h3><code>{escape(ficha['entrada'])}</code></div>"
            f"<div><h3>Sale</h3><code>{escape(ficha['salida'])}</code></div></div>"
        )
    s.append(
        '<div class="cifras">'
        f'<div class="cifra"><b>{par}</b><span>marca que batir</span></div>'
        f'<div class="cifra"><b>{h.umbral:.0%}</b><span>acierto mínimo para entrar</span></div>'
        f'<div class="cifra"><b>{tamano(h.tope_bytes)}</b><span>tope de tamaño</span></div>'
        f'<div class="cifra"><b>{len(resultados)}</b><span>envíos evaluados</span></div></div>'
    )
    s.append('<div class="bloque"><h3>Ranking: pasan el umbral, de menos a más bytes</h3>')
    s.append(_tabla([_fila(r, str(i), "") for i, r in enumerate(dentro, 1)],
                    "Nadie ha pasado el umbral todavía."))
    s.append("</div>")
    if fuera:
        s.append('<div class="bloque"><h3>Fuera del ranking: no llegan al umbral</h3>')
        s.append(_tabla([_fila(r, "—", "fuera") for r in fuera], ""))
        s.append("</div>")
    if desc:
        s.append('<div class="bloque"><h3>Descalificados</h3><ul>')
        for r in desc:
            s.append(f"<li><strong>{escape(str(r.get('nombre', r['envio'])))}</strong>: "
                     f"{escape(str(r.get('motivo', 'sin motivo registrado')))}</li>")
        s.append("</ul></div>")
    g = grafico(dentro, fuera, h)
    if g:
        s.append(f'<div class="bloque"><h3>Tamaño frente a acierto</h3>{g}</div>')
    s.append("</section>")
    return "".join(s)


def pagina(por_hoyo: dict[str, list[dict]], repo: str | None = None) -> str:
    secciones = "".join(seccion(hoyo(hid), rs) for hid, rs in sorted(por_hoyo.items()))
    todos = [r for rs in por_hoyo.values() for r in rs]
    fecha = max((r.get("fecha", "") for r in todos), default="")
    harness = max((r.get("harness", 0) for r in todos), default=0)

    def enlace(ruta: str, texto: str) -> str:
        return f'<a href="{escape(repo.rstrip("/"))}/{ruta}">{texto}</a>' if repo else texto

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>model-golf</title>
<meta name="description" content="Ranking público del modelo más pequeño capaz de resolver una tarea concreta.">
<style>{CSS}</style>
</head>
<body>
<main>
<header>
<h1>model-golf</h1>
<p class="lema">Gana el modelo más pequeño que resuelve la tarea. Se cuentan los bytes del fichero, no los parámetros.</p>
</header>
{secciones}
<section id="reglas">
<h2>Las reglas, en corto</h2>
<ul>
<li>Se envía un único <code>model.onnx</code>. Su tamaño en disco es la puntuación, con tokenizador y tablas dentro.</li>
<li>El runner es público y fijo. No se ejecuta código del participante: solo un grafo ONNX con operadores de una lista cerrada.</li>
<li>El acierto se mide contra un test oculto: comandas generadas con una semilla secreta y comandas escritas a mano.</li>
<li>Cuenta el pedido entero. Una línea mal y la comanda es un fallo.</li>
<li>Los modelos escritos a mano compiten en su propia categoría, <code>hand-coded</code>.</li>
</ul>
<p>{enlace("blob/main/RULES.md", "Reglas completas en RULES.md")}.</p>
</section>
<section id="enviar">
<h2>Cómo enviar un modelo</h2>
<ol>
<li>Entrena con los datos públicos o con el generador. Todo cabe en un portátil.</li>
<li>Exporta a ONNX y comprueba el resultado con el dev público.</li>
<li>Abre un pull request con tu carpeta en <code>submissions/&lt;hoyo&gt;/&lt;tu-envío&gt;/</code>.</li>
</ol>
<p>{enlace("blob/main/README.md", "Los pasos detallados están en el README")}.</p>
</section>
<footer>Resultados del {escape(fecha)} · harness v{harness}</footer>
</main>
</body>
</html>
"""


def genera(resultados: Path, salida: Path, repo: str | None = None) -> Path:
    por_hoyo = {
        d.name: lee_resultados(d) for d in sorted(resultados.iterdir()) if d.is_dir()
    }
    salida.mkdir(parents=True, exist_ok=True)
    destino = salida / "index.html"
    destino.write_text(pagina(por_hoyo, repo), encoding="utf-8")
    return destino


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="site")
    p.add_argument("--repo", help="URL del repositorio, para enlazar reglas y README")
    a = p.parse_args(argv)
    print(genera(Path(a.results), Path(a.out), a.repo))


if __name__ == "__main__":
    main()
