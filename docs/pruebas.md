# Verificación de EdgeCore 0.1

Pruebas de integración del 22 de diciembre de 2026. El entorno es Ubuntu 22.04.5 en WSL2 x86-64 con el kernel 6.6.87.2-microsoft-standard-WSL2. La compilación cruzada utiliza GCC 11.4 y ARMv8-A. La nativa utiliza GGML_NATIVE=ON. Ambas son Release con cuatro hilos de inferencia. **No hay resultados de una Orange Pi física.** En el host no se obtuvieron datos de temperatura.

| Elemento | SHA-256 |
| --- | --- |
| Gemma 4 E2B IT Q4_0 | `8e30dff3ac4c8434c49a7036fa15564bdbb6044e42bf04550bf1a096ad7e6a52` |
| ELF aarch64 | `02a3c94326de251fff12569f10895e23b77a14d8fcd57e9a25cf343d6a472c35` |
| ELF x86-64 | `3eebd8d2663c9ef66a45e159a824cf6193fb4e677aa8622234265f2a7c77ca7c` |

## Pruebas de integración

CTest pasó 4 de 4 en x86-64 y 4 de 4 con qemu-aarch64. La prueba de inferencia carga el GGUF real, usa 21 tokens en bloques de 8 y genera «Bogotá» antes de la señal de fin. El cargador advierte sobre la clasificación de dos tokens de control del GGUF y ajusta su lista de terminadores. La prueba terminó con EOG en ambos casos. El tiempo de QEMU no sirve para estimar el del RK3588S.

En x86-64 se comprobó además el rechazo de una entrada de 17 tokens más 250 de salida en una ventana de 256 y la denegación de carga con una reserva artificial de 65 536 MiB.

## Reserva grande con entrada corta

Se ejecutó tres veces la pregunta de la capital de Colombia en WSL con `--ctx 131072 --block 128 --max-new 12`, variando `--kv`. Las tres devolvieron Bogotá. Son solo 21 tokens de entrada. Los tamaños de contexto provienen de llama_get_memory_breakdown. Los buffers de cómputo informaron 53 421 120 bytes en los tres casos.

| KV | K+V calculado, bytes | Contexto con auxiliares, bytes | RSS máximo, KiB |
| --- | ---: | ---: | ---: |
| F16 | 814 743 552 | 814 743 552 | 3 433 208 |
| Q8_0 | 432 832 512 | 439 369 728 | 3 069 672 |
| Q4_0 | 229 146 624 | 235 683 840 | 2 870 640 |

## Recuperación en WSL

El banco de pruebas usa datos sintéticos y ejecución real del modelo. Por cada profundidad genera una clave aleatoria de seis dígitos con semilla 42. La pregunta solo identifica el registro Faro. Los distractores contienen otras claves. La posición indica el comienzo del registro objetivo. Cada fila corresponde a una ejecución con proceso nuevo, KV Q8_0 y bloque 128. Las tareas que coincidieron en WSL pudieron alterar las latencias. No usar estos tiempos para comparar hardware.

La prueba base con ventana 8192 procesó 20 tokens y generó 64, con 13,73 tokens/s de prefill, 11,15 tokens/s de generación, 8,90 s hasta el primer token y RSS máximo de 2 671 576 KiB. El prompt corto amplifica los costes fijos. Los [registros JSONL](wsl.jsonl) incluyen la respuesta y los parámetros de cada ejecución, con rutas relativas para facilitar la reproducción.

| Entrada | Posición | Esperado | Obtenido | Prefill tok/s | TTFT (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | 16 | 870487 | 870487 | 142.72 | 14.51 |
| 1000 | 489 | 316739 | 316739 | 137.51 | 13.68 |
| 1000 | 963 | 226225 | 226225 | 138.65 | 13.80 |
| 8168 | 16 | 870487 | 870487 | 120.73 | 75.18 |
| 8168 | 4073 | 316739 | 316739 | 122.52 | 68.54 |
| 8168 | 8131 | 226225 | 226225 | 133.67 | 68.14 |

Se reservaron 24 tokens para la respuesta. El modelo acabó por sí mismo tras emitir seis dígitos. Las seis coincidencias exactas validan estos casos concretos. Quedan pendientes 16K, 32K, 64K y 128K con entradas largas, así como todas las longitudes en la placa, lecturas de temperatura y estabilidad sostenida. Para replicar estas pruebas usar los comandos de la guía con `--recall --contexts 1024 8192`.
