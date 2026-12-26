# Backend NPU INT8

Esta página trata de Gemma 4 con texto. Las imágenes tienen [su página](gemma-images.md). El otro modelo que usa la NPU tiene la suya: [SenseNova-Decision](sensenova.md).

Estado a 22 de diciembre de 2026: **medido en la Orange Pi 5** (RK3588S, 8 GB, kernel del sistema sin cambios, driver RKNPU 0.9.2, runtime 2.3.2, disipación pasiva). La NPU acelera el prefill. En generación gana la CPU. Datos en bruto en [results](results).

## Resultado

Orden intercalado, cuatro hilos en los núcleos grandes, bloque 128, KV Q8_0. Mediana [mín–máx]. "CPU" es el ejecutable experimental con los kernels CPU nuevos y sin NPU: es la referencia justa para la NPU.

| Prefill, tok/s | Original CPU | Original NPU | CPU nueva | NPU nueva | NPU frente a CPU nueva |
| --- | ---: | ---: | ---: | ---: | ---: |
| 576 tokens, n=3 | 78,1 [75,9–78,8] | 73,2 [72,6–74,9] | 175,1 [162,8–181,1] | **322,1** [296,3–333,4] | +84 % |
| 1984 tokens, n=3 | 75,4 [74,1–75,9] | 73,1 [72,4–73,4] | 162,0 [160,7–167,2] | **283,6** [274,5–286,8] | +75 % |
| 5491 tokens, contexto 131.072 reservado, n=1 | – | – | 129,3 | **209,0** | +62 % |

| | Original CPU | CPU nueva | NPU nueva |
| --- | ---: | ---: | ---: |
| Arranque + primer token, 576 tokens | 10,7 s | **6,3 s** | 6,5 s |
| Arranque + primer token, 1984 tokens | 29,4 s | 15,2 s | **11,8 s** |
| Generación, 160 tokens, n=2 | 10,3–10,8 tok/s | 11,8–12,1 | 12,0–13,2 (mismo código CPU) |
| RSS máximo, 1984 tokens | 3,0 GiB | 3,0 GiB | 3,6 GiB |

- La mejora total (3,8–4,1 veces) **no es toda de la NPU**: unas 2,2 veces son kernels CPU y 1,6–1,8 veces son NPU.
- Cargar los pesos INT8 añade unos 1,7 s por arranque. En un proceso de un solo uso compensa a partir de unos 650 tokens. En un servicio se paga una vez.
- La recuperación de la clave fue correcta en todas las ejecuciones y no hubo fallos de NPU.
- Con 5491 tokens la generación baja a 6,7–7,4 tok/s: el objetivo de 12 no se cumple con contextos largos.
- Aguja al 50 % con contextos largos (n=1 por fila, NPU a 300 MHz, pico de 90 °C, KV Q8_0; `tools/npu/needle.sh`). Clave correcta y parada natural en las cuatro. TTFT incluye la carga del modelo:

  | Tokens | Backend | Carga | Prefill | tok/s | TTFT | Generación (6 tokens) |
  |---|---|---|---|---|---|---|
  | 8192 | CPU | 2,9 s | 73,6 s | 111,3 | 76,5 s | 3,8 tok/s |
  | 8192 | NPU | 9,2 s | 45,8 s | **178,8** | **55,0 s** | 7,2 tok/s |
  | 16384 | CPU | 3,0 s | 185,1 s | 88,5 | 188,1 s | 2,5 tok/s |
  | 16384 | NPU | 4,6 s | 138,3 s | **118,5** | **142,9 s** | 2,8 tok/s |

  **Superado:** con la atención en NPU son 29–32 s y 65–71 s. Ver [long-context.md](long-context.md).
  La ventaja de la NPU baja de +61 % a +34 %: la atención seguía en CPU y su coste crece con el cuadrado del texto. La generación se calcula con solo 6 tokens y la placa caliente: es orientativa.
- El contexto de 131.072 se reservó completo (RSS 4,0 GiB) pero **no se llenó**.

## Límite térmico

- A 1984 tokens el SoC llega a 84–90 °C en unos 12 s. `power_allocator` actúa desde 75 °C y al final limita CPU y NPU. **El objetivo "sin throttling sostenido" no se cumple con esta disipación.**
- Al activarse, la NPU baja a 300 MHz y **no se recupera al enfriarse**: `thermal-devfreq-0` vuelve a 0, `max_freq` sigue en 1 GHz y `cur_freq` se queda en 300 MHz. El tiempo de NPU de `ff` pasa de 0,96 a 1,73 s para 1984 tokens.
- Las pruebas de 1984 y 5491 tokens de la tabla son posteriores a los primeros picos térmicos y probablemente se hicieron en ese estado. Antes de ellos, el mismo prefill dio 322–346 tok/s en cuatro ejecuciones de perfilado.
- El ejecutable avisa por stderr si la NPU está por debajo de la mitad de su máximo. No cambia la frecuencia.

## Dónde se va el tiempo

Prefill de 616 posiciones, `profile`, ejecutable experimental:

| Nodo | CPU original | CPU + BF16 | NPU (primera versión) |
| --- | ---: | ---: | ---: |
| `per_layer_model_proj` (BF16) | **4514 ms** | 313 | 20 |
| FFN gate + up + down, capas 0–14 | 1789 | 1822 | 966 |
| Q, K, V y salida | 586 | 583 | 379 |
| Atención | 477 | 477 | 457 |
| Total | 7825 | 3598 | 2162 |

1. **El mayor cuello de botella no era de la NPU.** `per_layer_model_proj` (1536×8960) está en BF16 y ggml no tiene ruta NEON para él: 58 % del prefill.
2. Las capas 15–34 no cuentan en prefill: comparten KV y llama.cpp elimina sus filas sin logits.
3. La atención crece con el contexto. A 1984 tokens eran 2,8 de 6,5 s. ggml descuantiza cada fila V una vez por consulta y cabeza. `attention.hpp` lo hace una vez por tesela: 1,9 s, y en generación de 105 a 78–81 ms por cada seis tokens.
4. `tanh` de los logits: de 32,6 a 1,1 ms por cada seis tokens.
5. El backend RKNN anterior cubría 6 de las 106 proyecciones, en FP16. No aceleraba.

## Capacidades reales de RKNN 2.3.2 en RK3588S

| | Resultado |
| --- | --- |
| FP16×FP16, INT8×INT8→INT32 | Funcionan, exactos en `caps` |
| INT8×INT8→INT8 | Ejecuta, pero error L2 del 69 % sin ajustar escalas |
| INT4×INT4→INT16 | En diseño nativo funciona y es exacto: 400 de 400 celdas en cinco formas, 466–652 GMAC/s por núcleo a 300 MHz. Se satura en ±32767. En diseño normal, `abort()` en `caps` |
| INT8×INT8→FP32 | `abort()` en `caps` |
| FP16×INT8, FP16×INT4, INT8×INT4 | Rechazados (−5) |
| Máscaras de varios núcleos (3 y 7) | Rechazadas. Se usa un contexto por núcleo |

M=128, tres núcleos, GMAC/s, solo NPU / con conversiones. CPU NEON con Q4_0 en el motor: 154.

| Forma | INT8 | FP16 | INT4 (solo tiempo) |
| --- | ---: | ---: | ---: |
| 1536×12288 | 1188 / 755 | 448 / 358 | 3486 / – |
| 6144×1536, división por N | 358 / 304 | 142 / 130 | 766 / – |
| 6144×1536, división por K | 1179 / 748 | – | – |

- **K grande se reparte por K.** Con K≥4096 el rendimiento por N cae a cerca de un tercio, probablemente porque la activación no cabe en la memoria interna.
- A y C nativos ganan a los normales hasta M=256 y empatan con M mayor.
- Memoria con caché: 32 MiB se escriben en 2,7 ms y se sincronizan en 0,6–0,7 ms. Sin caché escribir cuesta 30–89 ms y leer 21–47 ms.
- Un núcleo da 613 GMAC/s, dos 1054 y tres 1291 (1536×12288, M=256). El tercero aporta poco: el límite es la DRAM.
- **M pequeño:** 1536×12288 tarda lo mismo de M=1 a M=32, unos 1,4 ms, porque manda leer los pesos. La CPU tarda 0,42 ms con M=1. El cruce está cerca de M=16. Por eso la generación sigue en CPU y `kMinRows` es 32. Estas filas se midieron con la NPU a 300 MHz.

FP16 e INT4 y las primeras filas de `micro.jsonl` son anteriores a `--warm`: incluyen la subida de frecuencia de la DRAM y tienen más dispersión.

## Diseño

| Decisión | Motivo |
| --- | --- |
| INT8×INT8→INT32, B y A/C en diseño nativo | 2,6 veces más rápido que FP16 y sin precisiones mixtas disponibles. INT4×INT4 exige activaciones de 4 bits y pesos con una escala por fila: con esos pesos el KL sube a 0,29–0,39 y el token más probable solo coincide en el 71–75 %. Girados como en [TurboQuant](own-text.md#turboquant), 0,19. |
| Q4_0 a INT8 con tabla de 16 entradas por bloque | Un bloque Q4_0 coincide con la celda de 32 valores del diseño nativo. No se materializa FP16. Escala por fila de salida. |
| Activación en dos pasadas INT8 (valor y residuo/254) | Una sola pasada da hasta 7,5 % de error en `ffn_down` por valores atípicos. |
| Unidades {gate, up} y {q, k, v} | Comparten entrada: una conversión y un envío. |
| A compartida por DMA-BUF entre los tres núcleos | Evita tres copias. |
| División por N; por K desde 4096 | Ver tabla anterior. |
| Bloque de 128 | 256 y 512 fueron más lentos: 263–269 y 244 frente a 309 tok/s. C deja de caber en caché. |
| Verificación exacta de 96 celdas INT32 en el primer uso | La salida entera es exacta. No requiere referencia CPU completa. |
| Rust: presupuesto, elección CPU/NPU, partición y bloques | `rust/rknn`. C++ solo hace FFI y kernels. |

No se copió código de terceros.

No se hizo caché persistente de pesos: convertir cuesta menos de 1 s de los 1,7 s y la caché INT8 ocuparía casi el doble que el GGUF Q4_0 en una tarjeta mucho más lenta que la RAM.

## Precisión con la NPU real

1023 tokens, bloque 128, frente a la CPU con el mismo modelo ([quality.jsonl](results/quality.jsonl)):

| Configuración | KL | Top‑1 igual | Perplejidad CPU / NPU |
| --- | ---: | ---: | ---: |
| **Por defecto** (dos pasadas salvo ple) | 0,0032 | 97,8 % | 28,28 / 28,44 |
| FFN gate/up con una pasada | 0,0073 | 96,0 % | 28,28 / 28,23 |
| Por defecto, atención original de ggml | 0,0041 | 97,6 % | 28,38 / 28,45 |

Error L2 máximo por ejecución: **1,58 %** (objetivo < 3 %), con 255 tokens. Es una muestra pequeña de texto técnico, no una evaluación general. El texto generado puede diferir del original por redondeo.

### Elección de las dos pasadas (simulado en PC, pesos reales)

256 tokens, bloque 128, error L2 por nodo frente a la CPU:

| Unidades con dos pasadas | Error medio down | Error máx. | KL | Top‑1 igual | Perplejidad CPU / NPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| ninguna | 5,06 % | 7,46 % | 0,0155 | 92,9 % | 26,56 / 25,89 |
| down | 0,96 % | 5,57 % | 0,0068 | 94,1 % | 26,56 / 26,38 |
| down, out | 0,96 % | 5,55 % | 0,0076 | 95,3 % | 26,56 / 26,42 |
| todas menos ple (defecto) | 0,96 % | 1,58 % | 0,0024 | 98,4 % | 26,56 / 26,56 |

Con 767 tokens y la configuración por defecto: KL 0,0028, top‑1 97,5 %, perplejidad 21,307 / 21,304. Muestra pequeña de texto técnico, no es una evaluación general. La referencia CPU también cuantiza activaciones, por lo que parte del error es suyo. La recuperación de la clave en 616 tokens fue correcta con 530 nodos en la NPU simulada. Con un envío fallido o una salida corrupta inyectados, la unidad pasa a CPU y la respuesta sigue siendo correcta.

## Reproducir

```bash
# PC (WSL): precisión e integración, nunca velocidad
LLAMA_DIR=... RKNN_INCLUDE=... bash tools/npu/sim.sh
# Placa: compila en /documents/edgecore/experimental/npu
bash tools/npu/deploy.sh
cd /documents/edgecore/experimental/npu
bash tools/npu/board-bench.sh micro      # caps, memoria, barridos M/K/N y variantes
bash tools/npu/board-bench.sh profile    # tiempo por nodo: CPU, CPU+BF16, NPU
bash tools/npu/board-bench.sh e2e        # original CPU/NPU y nueva CPU/NPU, intercalados. CTX, REPS, VARIANTS
```

`npu-bench sweep` verifica el resultado contra el producto con los pesos Q4_0 solo en INT8. En FP16 e INT4 mide tiempo, y la exactitud se comprueba en `caps`.

## Resultados negativos

- Bloques de 256 y 512, diseño normal, memoria sin caché y envío desde núcleos pequeños: iguales o peores.
- Recorrer C por teselas al convertir: sin mejora, retirado.
- Precalcular las escalas FP16 de K en la atención: sin mejora medible.
- NPU en generación: unas tres veces más lenta que la CPU por matriz.

## Recomendación de integración

1. **Integrar ya los kernels CPU** (`mul_bf16`, `tanh_f32`, `attention_q8`). Dan 2,2 veces más prefill sin NPU, sin más RAM y sin riesgo de driver. `attention_q8` exige KV Q8_0 contigua: con la KV paginada hay que adaptarlo o usará ggml.
2. **Integrar el backend INT8 para un servicio residente**, con los pesos cargados al arrancar, bloque 128, `--npu-mib 1024` y generación en CPU.
3. **Mejorar la disipación** y restaurar la frecuencia de la NPU tras un límite térmico. Sin eso el rendimiento sostenido es menor que el de la tabla.

## Pendiente

- Llenar el contexto de 131.072 y medir sesiones largas, después de resolver la temperatura.
- Repetir la tabla con la NPU a 1 GHz confirmado.
- CPU y NPU a la vez en la misma matriz. La CPU espera durante unos 2 de los 6 s del prefill de 1984 tokens.
