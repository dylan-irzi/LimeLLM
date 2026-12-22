# Velocidad de escritura y camino para subirla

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

## Generación especulativa: estimación, no medida

Google publica un borrador para E2B (`google/gemma-4-E2B-it-assistant`, 78 M de parámetros, 157.565.344 bytes, Apache 2.0). La revisión de llama.cpp en uso ya incluye la arquitectura `gemma4-assistant`, que comparte la KV del modelo grande. El modelo grande verifica cada token.

Con 3 borradores por paso, 18–20 ms supuestos para generarlos y entre 48 y 72 % de aceptación publicada en otros equipos (2,4–3,1 tokens por paso), la cuenta da 21–28 tok/s con texto corto, 16–21 con 8192 y 12–16 con 16384, siempre con la placa fresca. Faltan por medir la aceptación en español, el coste real del borrador y el efecto térmico.

## Valor por defecto corregido

`--npu-mib` valía 128 y solo cabía parte de las matrices: 8192 tokens se leían en 49–52 s. Con 768 son 28,9 s y con el nuevo valor de 1024, 30,2 s. Cuesta unos 0,5 GiB más de RAM (3,6 GiB de pico). `--backend` sigue siendo `cpu` si no se indica `auto`.

Con los 128 MiB antiguos la DDR estuvo casi siempre a 528–1068 MHz de 2112 durante el prefill (`dmc_ondemand`). No se ha cambiado: es un ajuste del sistema.
