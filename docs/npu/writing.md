# Velocidad de escritura y camino para subirla

Estas medidas son del motor `llama`. Las de `--motor propio`, en [own-text.md](own-text.md).

Orange Pi 5, 22-12-2026, Q4_0, KV Q8_0, 4 hilos A76, respuestas de 128 tokens salvo indicación. Cada cifra es una ejecución, excepto las tres del texto corto.

| Texto leído | Placa fresca (54–56 °C al empezar) | En caliente |
|---|---|---|
| 32 tokens | 14,5 / 14,4 / 13,8 tok/s | 11,1 (512 tokens seguidos desde 72 °C) |
| 8192 | 11,6 | 7,8 (justo después de leer) |
| 16384 | 9,6 | 4,2 (justo después de leer) |

En caliente la placa llega a 86–88 °C (primer límite del kernel: 75 °C, segundo: 85 °C). El ventilador `pwmfan` figura al máximo (pwm1 = 255); no hay lectura de vueltas, así que no se sabe si hay uno conectado.

## Qué limita

- Lectura de DRAM con cuatro A76: 25,7–27,4 GB/s. Un token lee 1,46 GB, así que el techo por token es de unos 18 tok/s aunque el cálculo fuese gratis.
- Varios tokens en el mismo lote reutilizan esa lectura. Mediana de `decode-batch` (ms, con logits en cada posición):

| Contexto | 1 | 2 | 3 | 4 | 5 | 8 | 4 frente a 1 |
|---|---|---|---|---|---|---|---|
| 0 | 74 | 113 | 165 | 90 | 156 | 178 | 1,2× |
| 8123 | 85 | 133 | 188 | 131 | 196 | 253 | 1,5× |
| 16315 | 94 | 156 | 224 | 180 | 246 | 370 | 1,9× |

Una segunda serie sin contexto dio 66 y 95 ms (1,4×). Los lotes de 2 y 3 son más caros que el de 4 porque el producto Q4_0 empaquetado trabaja de cuatro en cuatro filas.

## Generación especulativa

`--draft gemma-4-E2B-it-assistant-q8_0.gguf`. El borrador oficial de Google propone 3 tokens y el modelo grande los verifica en un lote de 4. Medido con 128 tokens, dos ejecuciones alternadas por caso, empezando a 56–57 °C:

| Texto | Sin borrador | Con borrador | Propuestas aceptadas |
|---|---|---|---|
| Código en Python | 10,7 / 13,3 tok/s | **26,2 / 28,2** | 79 de 125 |
| Correo formal | 13,9 / 13,6 | **21,6 / 21,4** | 69 de 155 |
| Explicación técnica | 13,2 / 13,8 | **17,6 / 18,8** | 51 de 177 |
| Cuento | 13,3 / 13,4 | **15,7 / 15,4** | 41 de 203 |
| Pregunta sobre 8192 tokens | 9,6 / 11,0 | 11,3 / 10,3 | 37 de 171 |
| Pregunta sobre 16384 tokens | 8,5 / 9,0 | 9,4 / 8,9 | 39 de 152 |

Con textos largos no hay mejora fuera del ruido térmico: verificar 4 tokens cuesta 1,5–1,9 veces lo que uno por la atención sobre miles de claves. El texto de prueba, con registros casi iguales, es además un caso desfavorable: el peso se reparte entre muchas claves.

Fidelidad: comparado token a token, el texto corto (4 casos) coincide y las ventajas entre candidatos son idénticas. En los largos las ventajas varían hasta 0,3 logits, probablemente por redondeo al cambiar el orden de las sumas (no comprobado), y con 8192 cambió el token 126 de 128, un empate con 0,02 de ventaja. Las claves de la aguja y del Registro 100 salen correctas con 8192 y 16384.

RAM: 0,11 GiB más. Archivo: 85,2 MB.

Uso: está activo por defecto en `limellm-npu-exp`. Con `--model` y `--prompt` el motor usa `--backend auto`, los A76 si puede aislarlos y el borrador si encuentra `gemma-4-E2B-it-assistant-q8_0.gguf` junto al modelo, junto al ejecutable o en la carpeta superior. `--draft off` lo desactiva. Si falta RAM para la NPU sigue en CPU, y si el borrador automático no carga sigue sin él. Con `--disk` no se usa.

Detalles:

- La KV es la del modelo grande. El borrador no escribe en ella; las propuestas rechazadas se retiran con `llama_memory_seq_rm`.
- Cabeza por grupos (`draft_head.hpp`): evalúa 4096 tokens de 262144, como la implementación de referencia. Junto con la elección directa del máximo, cada propuesta baja de unos 6,5 a 2,2–5,8 ms con texto corto, según la temperatura.
- Si el primer candidato tiene poca ventaja (1 logit, creciente con la posición) no se propone nada. `EDGE_DRAFT_SURE` fija otro umbral.
- La atención salta la fila V de las claves con peso relativo inferior a 3e-10. Con 16384 tokens la atención por token baja un 25 %.

Descartado: borrador en Q4_0 (acepta la mitad), solo su vocabulario en Q4_0 (acepta menos y no ahorra), BF16 (no acepta más y tarda el doble), suma de V en FP16 (poca ganancia y error superior a 1e-4), relleno entre paneles de V (sin efecto).

Preparación en el PC, sin torch ni transformers, con los archivos de `google/gemma-4-E2B-it-assistant` (sha256 del modelo `93682eb1c976…`):

`python -I tools/npu/convert_draft.py LLAMA/gguf-py CARPETA SALIDA.gguf q8_0`

## Valor por defecto corregido

`--npu-mib` valía 128 y solo cabía parte de las matrices: 8192 tokens se leían en 49–52 s. Con 768 son 28,9 s y con el nuevo valor de 1024, 30,2 s. Cuesta unos 0,5 GiB más de RAM (3,6 GiB de pico). `--backend` sigue siendo `cpu` si no se indica `auto`.

Con los 128 MiB antiguos la DDR estuvo casi siempre a 528–1068 MHz de 2112 durante el prefill (`dmc_ondemand`). No se ha cambiado: es un ajuste del sistema.
