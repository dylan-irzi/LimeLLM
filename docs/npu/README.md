# Backend NPU INT8 (experimental)

Estado a 22 de diciembre de 2026: **implementado y validado en PC con RKNN simulado. Sin ninguna medición propia en la Orange Pi.** Aún no se ha demostrado aceleración. Las cifras de velocidad de este documento son mediciones anteriores del proyecto, mediciones de terceros o estimaciones, y se indica cuál es cada una.

## Qué limita el prefill actual

Análisis del grafo de `gemma4.cpp` en la revisión fijada y de los registros de `docs/orangepi-rk3588.jsonl`.

1. **Las capas 15–34 no cuentan en prefill.** Comparten KV y llama.cpp elimina sus filas sin logits (`prune_shared`). Solo se calculan para el último token. Los pesos útiles para la NPU son los de las capas 0–14: unos 550 MiB en INT8, no 1,8 GiB.
2. **Las matrices Q4_0 explican solo una parte.** `cpu_check_us` da 8,3 ms por matriz 1536×6144 con M=128, es decir 145 GMAC/s. Las 0,55 GMAC por token de las capas 0–14 costarían unos 490 ms por bloque de 128. El bloque medido tarda 1624 ms.
3. **`per_layer_model_proj` (1536×8960) está en BF16** y `ggml_vec_dot_bf16` no tiene ruta NEON: sin la extensión bf16 usa un bucle escalar que acumula en `double`. Son 1,76 GMAC por bloque de 128. Estimación sin medir: 400–500 ms por bloque. También se ejecuta en cada token de decode.
4. El resto, unos 600 ms por diferencia, sería sobre todo atención con KV Q8_0. El perfilador lo dirá.
5. El backend anterior cubría 6 de las 106 proyecciones por bloque, en FP16, con tres conversiones de la misma entrada, diseño normal de A y C y referencia CPU en el primer uso.

## Diseño

| Decisión | Motivo |
| --- | --- |
| INT8×INT8→INT32, B y A/C en diseño nativo | Terceros miden en RK3588 1563 GFLOPS en INT8, INT4 sin escalado con M y ausencia de precisiones mixtas ([rk-llama.cpp](https://github.com/nobuddhy/rk-llama.cpp), MIT). Verificar con `npu-bench caps`. |
| Q4_0 a INT8 con tabla de 16 entradas por bloque | Un bloque Q4_0 coincide con la celda de 32 valores del diseño nativo. No se materializa FP16. Escala por fila de salida. |
| Activación en dos pasadas INT8 (valor y residuo/254) | Una sola pasada da hasta 7,5 % de error en `ffn_down` por valores atípicos. |
| Unidades {gate, up} y {q, k, v} | Comparten entrada: una conversión y un envío. |
| A compartida por DMA-BUF entre los tres núcleos | Evita tres copias. |
| División por N; por K en 12288 | El driver segmenta B a partir de K=8192. |
| Verificación exacta de 96 celdas INT32 en el primer uso | La salida entera es exacta. No requiere referencia CPU completa. |
| Rust: presupuesto, elección CPU/NPU, partición y bloques | `rust/rknn`. C++ solo hace FFI y kernels. |

No se copió código de terceros.

**Caché persistente de pesos: aplazada.** El GGUF guarda esos pesos en 4 bits y la caché INT8 ocupa casi el doble. Si leer del NVMe es el límite, reconvertir debería ser más rápido que cargarla. Comparar `npu_setup_us` en frío y en caliente antes de implementarla.

## Precisión (PC, producto INT8 exacto simulado, pesos reales)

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
bash tools/npu/board-bench.sh e2e        # original, CPU, CPU+BF16, NPU, alternados
```

`npu-bench sweep` verifica el resultado contra el producto con los pesos Q4_0 solo en INT8. En FP16 e INT4 mide tiempo, y la exactitud se comprueba en `caps`.

## Pendiente en la placa, por orden

1. `caps`: confirmar INT8 nativo, M=1024 y A importada por descriptor. El diseño depende de ello.
2. `profile`: confirmar o descartar el peso de BF16 y de la atención.
3. Ajustar `PlanCosts` en `backend.cpp`. Los valores actuales son supuestos.
4. `e2e`: separar siempre la ganancia del kernel BF16, que es de CPU, de la ganancia de la NPU.
5. M=1–16 para decidir sobre decode. Hipótesis: gana la CPU, porque INT8 lee casi el doble de bytes por token que Q4_0.
