# Cabeza rápida: matriz de salida en dos pasos

Medido el 24 de diciembre de 2026 en la Orange Pi 5 (RK3588S, 8 GB), 4 hilos en los A76, KV Q8_0, bloque 128. La NPU estaba a 300 MHz en todas las pruebas.

## Problema

La matriz de salida (`token_embd`, 262144 × 1536, Q8_0) ocupa 408 MiB y se leía entera por cada token: 17,9 de 79,3 ms, entre el 21 y el 26 % de la generación. Además, llama.cpp guardaba una segunda copia reempaquetada en RAM.

## Solución

1. `tools/npu/make_head.py` crea un archivo de 90 MiB con toda la matriz a 4, 2 y 1 bits. Las dimensiones que más pesan en los estados reales del modelo llevan más bits.
2. `backends/rknn/fast_head.hpp` puntúa todo el vocabulario con esa copia (tablas de 16 entradas, NEON `TBL`).
3. Los candidatos, unos 30 por token, se recalculan con las filas Q8_0 originales, leídas del mapeo del GGUF.
4. Si no hay margen suficiente para descartar el resto, se usa la matriz completa.
5. Con borrador, las filas se verifican en orden y se para en la primera propuesta rechazada.

## Acierto

3145 decisiones de 32 peticiones que no se usaron para construir el archivo, frente a la matriz completa (`head-check`):

| Margen `z` | Errores | Usa la matriz completa |
|---:|---:|---:|
| 2 | 8 | 0 % |
| 3 | 1 | 0 % |
| 4 | 0 | 0 % |
| **6 (defecto)** | **0** | **1,0 %** |
| 12 | 0 | 30,6 % |

La garantía es estadística, no matemática. En el motor, el texto fue idéntico con y sin cabeza rápida en las cinco peticiones comparadas (resumen, código, relato, tabla y japonés). También lo fue al forzar la matriz completa en todos los tokens (`EDGE_HEAD_Z=60`).

## Velocidad y memoria

Mismo ejecutable, 639 tokens de entrada:

| Configuración | Generación, tok/s | Pico de RAM, MiB |
|---|---:|---:|
| NPU sin borrador, n=3 | 11,4 → **13,3** (+17 %) | 2664 → **1979** |
| NPU con borrador, orden alterno, n=4 | 18,8 → **20,0** de media (+6 %) | 2771 → **2089** (en otra tanda) |
| Solo CPU, sin borrador, n=1 | 9,6 → **11,3** | 2034 → **1326** |

- Con borrador la mejora no es constante: 18,1–21,9 tok/s frente a 18,5–19,0. En una tanda anterior de n=3, siempre en el mismo orden y con la rápida al final, salió 19,6 → 18,9.
- El prefill no cambia (unos 310–320 tok/s).
- La matriz de salida pasa de 17,9 a 4,4 ms por token. Queda limitada por el cálculo, no por la RAM.

Contextos, con borrador, n=1. La clave se encontró en todos los que se llenaron. La generación se calcula con muy pocos tokens y es orientativa:

| Contexto | Prefill, tok/s | Generación, tok/s | Primer token | Pico, MiB |
|---|---:|---:|---:|---:|
| 8192 lleno | 279 → 278 | 10,5 → 14,4 | 34,1 → 33,2 s | 2806 → 2089 |
| 16384 lleno | 252 → 250 | 6,9 → 8,6 | 70,2 → 69,0 s | 2864 → 2143 |
| 32768 lleno | – → 206 | – → 6,4 | – → 162,6 s | – → 2251 |
| 131072 reservado, 15 tokens de entrada | – | – | 3,8 → 2,9 s | 2516 → 1793 |

## Descartado

Reducir dimensiones (PCA a 64–384 en INT8): el token correcto quedaba entre 256 candidatos solo en el 74–99 % de los casos.

## Uso

El motor busca `gemma-4-E2B-it-head.bin` junto al modelo o al ejecutable. `--head off` la desactiva y `--head RUTA` elige otra. No se usa con `--disk`. Solo sirve para elección voraz: los tokens que no son candidatos quedan en −inf.

```bash
bin/head-states MODELO.gguf benchmarks/npu/head_prompts.txt a.f32 100 0 64    # construir
bin/head-states MODELO.gguf benchmarks/npu/head_prompts.txt t.f32 100 64 32   # comprobar
python3 -I tools/npu/make_head.py MODELO.gguf gemma-4-E2B-it-head.bin --states a.f32
bin/head-check MODELO.gguf gemma-4-E2B-it-head.bin t.f32
```

Necesita el parche `tools/npu/llama-release-pages.patch`, que evita la copia reempaquetada de la matriz de salida. Sin él la cabeza se desactiva con un aviso.
