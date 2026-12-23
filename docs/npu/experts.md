# Expertos en SSD: estudio de viabilidad

Idea: capas compartidas y atención fijas en RAM, y expertos leídos del SSD con caché LRU.

**Gemma 4 E2B no tiene expertos** (`enable_moe_block: false`). Usa todos sus pesos en cada token, así que la idea exige otro modelo. El de la familia es Gemma 4 26B-A4B: 30 capas, 128 expertos por capa, 8 activos.

Nada de lo siguiente se ha ejecutado con ese modelo. Es un cálculo con el ancho de banda medido en la placa.

| Dato | Valor |
|---|---|
| Archivo Q4_0 de ggml-org | 14,62 GB |
| Expertos (calculado de la configuración) | 12.85 GB |
| Resto, fijo en RAM | 1.77 GB |
| Expertos leídos por token sin caché | 803 MB en 720 bloques de 1,115 MB |
| Caché posible con 5,5 GB libres | unos 3,2 GB, el 25 % |
| Lectura de esos bloques en la eMMC, medida | 62–66 MB/s |
| DRAM, medida | 25,7 GB/s |

Techo de escritura en tok/s, sin contar cómputo ni solapar lectura y cálculo:

| Almacenamiento | Sin aciertos | LRU, 74 % | Con predicción, 92 % |
|---|---|---|---|
| eMMC actual (medido) | 0,08 | 0,30 | 0,89 |
| SSD, supuesto 400 MB/s | 0,47 | 1,62 | 3,75 |
| Todo en RAM (placa de 16 GB o más) | 9,98 | | |

Los aciertos son la media publicada por [SeqMoE](https://arxiv.org/pdf/2609.12978) con caché del 25 %, en otros modelos. [Ferry](https://arxiv.org/pdf/2612.14885) da un 55 % con LRU y 16 de 128 expertos por capa en Qwen3-30B-A3B. Para Gemma habría que medirlos.

## Hardware

- La ranura M.2 está ocupada por la WiFi Broadcom, que lleva la ruta de red por defecto (`eth0` está desconectado). Un NVMe exige pasar a cable o WiFi USB.
- El puerto PCIe anuncia 5 GT/s x1: 500 MB/s teóricos. Los 400 MB/s son un supuesto; un SSD más rápido no se aprovecharía.

## Quién ejecuta las capas compartidas

- `librkllmrt`: ni el README ni el CHANGELOG (hasta 2.0.0) de [rknn-llm](https://github.com/airockchip/rknn-llm) documentan modelos con expertos, ejecutar solo algunas capas o aportar pesos desde fuera. No se revisó `rkllm.h`.
- Biblioteca propia: la atención larga y las proyecciones de EdgeCore ya usan la NPU por MatMul, y sirven de base.
- llama.cpp: `--moe-cache-mib` guarda expertos en la memoria de una GPU, no lee de disco. En CPU la caché sería la de páginas de `mmap`.

## Conclusión

No sirve para llegar a 16 tok/s en esta placa: incluso con SSD y predicción el techo es de 3,75 tok/s. Serviría para tener un modelo mayor y lento. Un modelo de expertos pequeño que quepa entero en RAM evita el disco.

`python3 tools/npu/expert-read.py ARCHIVO [segundos]` repite la medición de lectura.
