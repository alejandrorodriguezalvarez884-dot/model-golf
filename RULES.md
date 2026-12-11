# Reglas de model-golf

Gana el modelo más pequeño que pasa el umbral de calidad del hoyo. Nada más.

> Estado: v0.2. Umbral y tope del hoyo 1 fijados con los tres baselines
> (el mayor, de 857 KB, acierta el 85 %). Lo que sigue marcado como
> **provisional** puede cambiar antes de abrir los envíos.

## 1. Qué se envía

Un único fichero `model.onnx` y un `meta.json` con nombre, autor, descripción
y categoría. No se envía código: el runner es fijo, público e igual para todos.

## 2. Qué cuenta como tamaño

Los bytes de `model.onnx` tal cual se envía, medidos con `os.path.getsize`.

- Todo lo que el modelo necesita va dentro: pesos, embeddings, vocabulario y
  cualquier tabla auxiliar. No hay tokenizer aparte ni ficheros de datos externos.
- El runner no descomprime nada. Quien quiera comprimir pesos lo hace dentro
  del grafo, con operadores permitidos, y esos operadores también cuentan.
- Tope del hoyo 1: **1 048 576 bytes**.

## 3. Contrato de inferencia

El modelo es un predictor del siguiente byte. El bucle lo pone el runner.

| Tensor | Tipo | Forma | Contenido |
|---|---|---|---|
| entrada `src` | int64 | `[1, S]` | bytes UTF-8 del texto de entrada, `1 ≤ S ≤ 256` |
| entrada `prefix` | int64 | `[1, T]` | byte `0` seguido de los bytes ya generados, `1 ≤ T ≤ 129` |
| salida `logits` | float32 | `[1, 256]` | puntuación de cada posible siguiente byte |

Decodificación (fija):

1. `prefix = [0]`.
2. Se ejecuta el modelo y se toma `argmax(logits)`; en caso de empate, el índice menor.
3. Si es `0`, fin. Si no, se añade a `prefix` y se vuelve al paso 2.
4. Tope de 128 bytes generados; si se alcanza sin emitir `0`, la respuesta es inválida.

Los bytes generados se decodifican como UTF-8 y se interpretan con la
gramática del hoyo. Sin beam search, sin reintentos, sin postproceso.

## 4. Límites de ejecución

- CPU, un solo hilo, sin GPU, sin red, sistema de ficheros de solo lectura.
- 512 MB de RAM.
- Tiempo total para todo el test: **10 minutos (provisional)** en la máquina
  de referencia. Además, 5 segundos como máximo por ejemplo.
- La inferencia debe ser determinista.

Superar cualquier límite descalifica el envío.

La evaluación oficial corre en un contenedor Docker sin red (`docker/Dockerfile`).
En local, el harness lanza un proceso aparte que solo recibe los textos, nunca
las respuestas; en macOS lo envuelve además en `sandbox-exec`, sin red y sin
permiso de escritura.

## 5. Qué grafo se admite

- Solo operadores estándar del dominio `ai.onnx`, opset 13 a 21, de la lista
  blanca de `src/modelgolf/validador.py`.
- Prohibido: operadores custom, datos externos (`external_data`), operadores de
  cadenas, operadores aleatorios y control de flujo (`If`, `Loop`, `Scan`).
- La arquitectura es libre dentro de esa lista: RNN, transformer, convoluciones,
  tablas, lo que quepa.

## 6. Puntuación

1. Se mide el **acierto exacto**: fracción de ejemplos del test oculto cuyo
   pedido predicho es idéntico al de referencia.
2. Un envío **pasa** si su acierto es ≥ **80 %**.
3. Entre los que pasan, se ordena por bytes, de menos a más. A igualdad de
   bytes, gana el de mayor acierto; a igualdad de ambos, el más antiguo.

Los envíos que no pasan aparecen en la tabla, fuera del ranking.

## 7. Datos

- **Train público**: 100 000 comandas del generador del repo con semilla
  pública, más un `dev` de 2 000 para validar en local. Se regeneran con un
  comando y salen idénticas en cualquier máquina. Cualquiera puede generar más
  con otra semilla.
- **Test oculto** (2 254 comandas), en dos partes que no se publican:
  - Sintética (2 000): el mismo generador con una semilla secreta. Ningún
    texto coincide con los del train y el dev públicos.
  - Salvaje (254): comandas escritas a mano, con formas de hablar que el
    generador no produce. Se publican otras 50 de muestra en
    `data/comanda/salvajes_muestra.jsonl`.
- Vale entrenar con cualquier dato: más ejemplos del generador, datos propios,
  destilación de un modelo grande. Esto es destilación como deporte.

## 8. Trampas

Prohibido:

- Usar el test oculto, o cualquier filtración suya, para entrenar o ajustar.
- Sondear el test a base de envíos. Límite: 3 envíos por participante y día.
  El test salvaje rota por temporadas; al rotar se reevalúan todos los envíos.
- Cualquier intento de sacar información del entorno de evaluación o de
  escapar de él.

No es trampa, pero se etiqueta:

- **Pesos escritos a mano.** Como el runner es fijo, toda la lógica vive en el
  fichero y cuenta en bytes. Aun así, cada envío declara su categoría:
  `trained` (los pesos salen de un entrenamiento) o `hand-coded` (alguno está
  puesto a mano). La tabla permite filtrar.

No hay lógica escondida en el runner que valga: el runner no conoce la carta
más que para validar la salida, y es el mismo para todos.

## 9. Categoría microcontrolador (preparada, sin abrir)

Pensada para modelos que corran en un microcontrolador. Aún no se evalúa,
pero el formato ya la contempla:

- `meta.json` lleva un campo `track`: `open` (por defecto) o `mcu`.
- Requisitos previstos para `mcu`: pesos y activaciones int8, formas estáticas
  (entradas rellenadas a longitud fija) y una lista blanca de operadores más
  corta, la que soportan los runtimes de microcontrolador.
- Además del tamaño en disco, contará la memoria en ejecución. De momento el
  harness guarda en cada resultado el pico de memoria del proceso y la lista
  de operadores del modelo que esa categoría no admitiría (`fuera_de_mcu`).

## 10. Hoyo 1: la comanda

Entrada: lo que dice un cliente en un bar, en castellano coloquial.
Salida: el pedido final en forma canónica, que el runner convierte a JSON.

```
entrada:  ponme dos cañas y un café con leche, bueno no, que sean tres cañas
          y el café descafeinado con leche de avena
salida:   1 cafe_leche+descafeinado+leche_avena|3 cana
JSON:     {"items": [
            {"producto": "cafe_leche", "cantidad": 1,
             "modificadores": ["descafeinado", "leche_avena"]},
            {"producto": "cana", "cantidad": 3, "modificadores": []}]}
```

### Gramática de salida

```
pedido   := "" | linea ("|" linea)*
linea    := CANTIDAD " " PRODUCTO ("+" MOD)*
CANTIDAD := entero de 1 a 99, sin ceros a la izquierda
```

- `PRODUCTO` y `MOD` son identificadores de la carta
  (`src/modelgolf/holes/comanda/carta.py`).
- Cada producto admite solo sus modificadores, y algunos son incompatibles
  entre sí (por ejemplo `media` y `tapa`).
- El orden de líneas y modificadores da igual. Dos líneas con el mismo
  producto y los mismos modificadores equivalen a una con la suma.
- La cadena vacía es un pedido vacío: el cliente lo canceló todo.
- Una salida que no cumple la gramática o la carta cuenta como fallo.

### Criterios de anotación

1. Cuenta solo lo que el cliente quiere al final. Las correcciones se aplican
   ("dos cañas, no, mejor tres" son tres) y lo que se retira desaparece.
2. Sin cantidad explícita, es una unidad.
3. Un modificador solo aparece si el cliente lo dice. Lo que viene por
   defecto no se anota.
4. Saludos, muletillas y charla que no es pedido se ignoran.

### Criterios léxicos

La lista completa de formas está en `src/modelgolf/holes/comanda/lexico.py`.
Los que más dudas dan:

| Lo que se dice | Lo que es |
|---|---|
| "un café", "un cafelito", "un expreso" | `cafe_solo` |
| "un con leche" | `cafe_leche` |
| "un descafeinado" a secas | `cafe_solo+descafeinado` |
| "una cerveza", "una birra" | `cana` |
| "un botellín" | `quinto` (pero "un botellín de agua" es `agua`) |
| "una mediana" | `tercio` |
| "un cubata" a secas | `ron_cola` |
| "una coca", "una cola" | `cola` (pero "un cola cao" es `colacao`) |
| "una clara", "una clara con limón" | `clara` (el limón viene por defecto) |
| "un tinto de verano con casera" | `tinto_verano` (la casera viene por defecto) |
| "un nestea", "un té frío" | `te_frio` (pero "un té con hielo" es `te+con_hielo`) |
| "una de bravas", "unas bravas" | `bravas` (ración entera) |
| "media de bravas" | `bravas+media` |
| "un rioja", "una copa de rioja" | `rioja` (la botella es `rioja+botella`) |
| "light", "sin azúcar", "cero" en un refresco | `zero` |
| "0,0" en una cerveza | `sin_alcohol` |

Lo que no está en la carta (pan, cubiertos, la cuenta) se ignora.
