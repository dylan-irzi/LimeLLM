# Contexto largo: atención en NPU y uso del disco

Medido el 22 de diciembre de 2026 en la Orange Pi 5, con la NPU a 300 MHz (limitada por temperatura), KV Q8_0, cuatro hilos. Prueba de la aguja: clave de seis dígitos en la mitad del texto. Una ejecución por fila salvo indicación. Datos en [results/long-context.jsonl](results/long-context.jsonl).

## Resultado

| Tiempo total del proceso | 8192 tokens | 16384 tokens |
| --- | ---: | ---: |
| Solo CPU | 78,9 s | 189,7 s |
| NPU, versión anterior (`ad79985`) | 57,1 s | 146,5 s |
| **NPU con atención en NPU** (n=6 y n=4) | **35,6–38,0 s** | **72,2–77,3 s** |
| **Otra pregunta sobre el mismo texto, `--kv-cache`** (n=3) | **4,9–5,2 s** | **5,5–5,7 s** |
| Pesos en disco, `--disk` (como AirLLM) | 438 s | 786 s |

El total incluye cargar el modelo y responder con 6 tokens.

| Prefill | 8192 | 16384 |
| --- | ---: | ---: |
| CPU | 73,0 s | 184,9 s |
| NPU anterior | 45,8 s | 138,3 s |
| NPU con atención | 29,1–31,6 s (259–282 tok/s) | 65,3–70,7 s (232–251 tok/s) |

Generación de 128 tokens con el texto ya en memoria: 11,2 tok/s con 8192 y 9,1 tok/s con 16384 si la placa parte de 58 °C. Justo después de leer el texto, con la placa a 80 °C, baja a 5,8 y 3,9 tok/s: el límite es térmico.

## Qué procesador hace cada parte

| Caso | Matrices de capas 0–14 | Atención |
| --- | --- | --- |
| Generación, o bloques de menos de 32 tokens | CPU | CPU, claves repartidas entre hilos |
| Prefill con menos de 512 claves visibles | NPU | CPU |
| Prefill con 512 claves o más | NPU | NPU (`npu_attention.hpp`) + softmax en CPU |

La decisión es automática (`edge_npu_attention` en Rust). `EDGE_NPU_ATTN=0` la desactiva y `EDGE_NPU_ATTN=N` fija el umbral. La parte de NPU crece con el texto: sin este cambio, la atención en CPU pasaba de 18 de 44 s con 8192 tokens a unos dos tercios con 16384 (estimado).

## Atención en NPU

- Teselas de 512 (globales) o 256 (locales) consultas por 768 claves: `QK^T` en NPU, softmax en CPU, `PV` en NPU. Las teselas se unen con (máximo, suma), sin aproximar el softmax.
- Seis carriles sobre cuatro A76: mientras unos esperan a la NPU otros calculan.
- La KV de ggml sigue siendo la fuente. Hay una copia INT8 en memoria DMA (1 KiB por token y capa global, 48 MiB con 16384) que solo refresca las filas de `GGML_OP_SET_ROWS`. Límite `EDGE_NPU_ATTN_MIB`, 256 por defecto. Si no cabe, sigue en CPU: con contextos cercanos a 131.072 hay que subirlo.
- Atención con 8192 tokens: 18,4 s en CPU, 6,9 s con NPU.
- En generación, cada hilo descuantizaba toda la V para dos consultas. Con las claves repartidas baja de 230 a 95 ms por 6 tokens con 8192.

## Respuestas

- Clave correcta en las 10 lecturas completas con la NPU nueva (clave al 5, 50 y 95 % del texto; con 16384, al 5 y 50 %) y en las 6 consultas con KV guardada: Faro, Registro 100 y Registro 300 en ambos tamaños.
- Con la KV guardada de otro documento, el motor la descarta, vuelve a leer y acierta.
- Frente a la CPU, texto técnico de 2047 tokens, todas las posiciones:

| | KL | Mismo token más probable | Perplejidad CPU / NPU |
| --- | ---: | ---: | ---: |
| NPU, atención en CPU | 0,0036 | 98,2 % | 7,727 / 7,727 |
| NPU, atención en NPU | 0,0049 | 98,0 % | 7,727 / 7,695 |

- No se midió KL con más de 2047 tokens.

## Disco

### Pesos por capas (`--disk`)

Idea de [AirLLM](https://github.com/lyogavin/airllm) (Apache 2.0) con implementación propia en `backends/disk/stream.hpp`, sin código suyo: solo están en RAM la capa en uso y la siguiente, que un hilo adelanta.

- **Reduce RAM, no tiempo.** RSS durante la inferencia: 0,54 GiB con 8192 tokens y 0,60 con 16384, frente a 3,0 GiB. Pico del proceso, carga incluida: 0,94 y 1,0 GiB.
- Generar un token exige leer 1,46 GB. A 64,5 MB/s son 22,5 s por token (0,044 tok/s). 128 tokens serían unos 48 minutos.
- El prefill también es más lento: sin la copia reempaquetada en RAM se pierden los kernels Q4_0 rápidos de ggml.
- Un SSD de 400 MB/s daría unos 0,3 tok/s. Mientras el modelo quepa en RAM no compensa. Sirve para modelos que no caben.
- Expulsa el modelo de la caché: el siguiente arranque normal lo lee de nuevo (20 s o más).

### Contexto guardado (`--kv-cache RUTA`)

Guarda la KV del documento tras leerlo. Otra pregunta sobre el mismo texto la carga (30 MB y 0,45 s con 8192; 57 MB y 0,86 s con 16384, con la caché del archivo vaciada) y evalúa solo la pregunta.

- El archivo lleva los tokens del documento y el tamaño del GGUF. Si el texto cambia, se vuelve a leer y se sobrescribe.
- La KV contiene el texto del documento en forma recuperable: protegerlo igual que el original.
- Uso: `--file documento.txt --question "..." --kv-cache doc.kv`.
- En un servicio residente la carga del modelo (3 s) desaparece y quedan 1–1,5 s hasta el primer token.

## Negativos

- Capas locales en 3 teselas en lugar de 4: 40 % más lentas.
- Capas locales en CPU con las globales en NPU: 2 s peor con 8192.
- Diseño normal para C: la NPU tarda 1,8 veces más.
- Softmax en FP16 con las conversiones de ARM: sin mejora. En el A76 admiten una cada 4 ciclos. Con redondeo por suma sí mejora.

## Reproducir

`KEY=870487 DEPTH=50 bash tools/npu/long-context.sh 8192 --backend hybrid --npu-mib 1024 [--kv-cache RUTA] [--question TEXTO]`

`--disk` requiere `--backend cpu`.
