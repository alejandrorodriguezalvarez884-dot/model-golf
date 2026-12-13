# model-golf

Ranking público del modelo más pequeño capaz de resolver una tarea concreta.
Destilación extrema como deporte: gana quien pasa el umbral de calidad con
menos bytes.

- **Hoyo 1, la comanda:** convertir lo que dice un cliente en un bar, en
  castellano coloquial, en un pedido estructurado.
  Pasa quien acierta el 80 % del test oculto con un modelo de 1 MB como mucho.
- Reglas: [RULES.md](RULES.md).

## Ranking del hoyo 1

| Modelo | Bytes | Acierto | Pasa |
|---|---|---|---|
| comandero-4bit | 136.852 | 85,6 % | sí |
| baseline-grande | 856.874 | 85,4 % | sí |
| baseline-mediano | 148.855 | 63,0 % | no |
| baseline-pequeno | 36.356 | 3,6 % | no |
| siempre-una-caña | 455 | 0,3 % | no |

La marca que batir son los 136.852 bytes de `comandero-4bit`. Un pedido
sencillo lo acierta casi cualquier modelo; lo difícil son los cambios de
opinión al final de la frase y las comandas escritas por personas, donde el
mejor modelo se queda en el 54 %.

La página del ranking se genera a partir de `results/`, sin instalar nada:

```bash
sh build.sh
```

Está publicada en GitHub Pages:
<https://alejandrorodriguezalvarez884-dot.github.io/model-golf/>. Cada
resultado nuevo que llega a `main` la actualiza
([pages.yml](.github/workflows/pages.yml)).

## Cómo enviar un modelo

Un envío es una carpeta en `submissions/<hoyo>/<tu-envio>/` con dos ficheros:

- `model.onnx`: el modelo, que cumple el contrato de [RULES.md](RULES.md)
  (entradas `src` y `prefix`, salida `logits`).
- `meta.json`:

```json
{
  "nombre": "mi-modelo",
  "autor": "tu nombre o alias",
  "hoyo": "comanda",
  "categoria": "trained",
  "track": "open",
  "descripcion": "Una frase sobre cómo está hecho."
}
```

`categoria` es `trained` o `hand-coded`. Hay un ejemplo mínimo en
[submissions/comanda/siempre-una-cana](submissions/comanda/siempre-una-cana).

Para evaluarlo tú con el dev público:

```bash
uv run python -m modelgolf.evaluar submissions/comanda/mi-modelo --test data/comanda/dev.jsonl
```

Cuando te convenza, abre un pull request con tu carpeta. El resultado oficial
sale del mismo comando contra el test oculto, se guarda en
`results/comanda/<tu-envio>.json` y entra en el ranking.

El evaluador no ejecuta código tuyo: valida el grafo ONNX contra una lista
cerrada de operadores y lo corre en un proceso sin red ni escritura en disco.

## Baselines

Tres transformers a nivel de byte, entrenados solo con el generador en un
portátil (entre 15 y 55 minutos cada uno en un MacBook, sin GPU dedicada). Sirven de punto de partida:

```bash
uv sync --extra dev --extra train
```

```bash
uv run python baselines/comanda/entrena.py --nombre grande --d 128 --cabezas 4 --capas-enc 3 --capas-dec 2 --ffn 256 --pasos 30000 --lr 1e-3
```

```bash
uv run python baselines/comanda/exporta.py --nombre grande
```

El mediano usa `--d 64 --cabezas 4 --capas-enc 2 --capas-dec 1 --ffn 128` y el
pequeño `--d 24 --cabezas 2 --capas-enc 2 --capas-dec 1 --ffn 48`. La
exportación cuantiza los pesos a int8, que cuesta alrededor de un punto de
acierto y divide el tamaño casi por cuatro.

`comandero-4bit` sale del mismo código con dos trucos más: una sola capa
aplicada varias veces (`--comparte`), que da profundidad sin gastar bytes, y
pesos de 4 bits afinados con cuantización simulada:

```bash
uv run python baselines/comanda/entrena.py --nombre c96 --d 96 --cabezas 4 --capas-enc 4 --capas-dec 3 --ffn 256 --comparte --pasos 45000 --lr 1.5e-3 --ejemplos 3000000
```

```bash
uv run python baselines/comanda/entrena.py --nombre c96q4 --desde c96 --bits 4 --pasos 12000 --lr 5e-4 --calentamiento 300 --ejemplos 1500000
```

```bash
uv run python baselines/comanda/entrena.py --nombre c96q4b --desde c96q4 --bits 4 --pasos 12000 --lr 2e-4 --calentamiento 300 --ejemplos 1500000 --semilla 1
```

```bash
uv run python baselines/comanda/exporta.py --nombre c96q4b --envio comandero-4bit
```

## Datos del hoyo 1

Cada línea es un JSON con `id`, `text` (la comanda), `target` (el pedido en
forma canónica) y `tags` (los fenómenos que contiene). Los datos generados
traen también `target_en_orden`, el mismo pedido con las líneas en el orden en
que se piden: como el orden no puntúa, suele ser mejor objetivo para entrenar.

```bash
uv run python -m modelgolf.holes.comanda.datos train --out data/comanda/train.jsonl
```

```bash
uv run python -m modelgolf.holes.comanda.datos dev --out data/comanda/dev.jsonl
```

En `data/comanda/salvajes_muestra.jsonl` hay 50 comandas escritas a mano, del
mismo estilo que la parte salvaje del test oculto.

## Categoría microcontrolador

Aún no está abierta. Cada resultado ya guarda qué operadores del modelo quedan
fuera del subconjunto previsto para microcontrolador (`fuera_de_mcu`) y el pico
de memoria del proceso, para poder abrirla sin reevaluar a mano. Los detalles
están en la sección 9 de [RULES.md](RULES.md).

## Desarrollo

```bash
uv sync --extra dev
```

```bash
uv run pytest
```
