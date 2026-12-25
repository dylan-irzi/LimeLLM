# Memoria: pesos duplicados en la CPU

Medido el 24 de diciembre de 2026 en la Orange Pi 5, con `limellm-npu-exp --backend cpu --draft off`, 4 hilos, KV Q8_0, contexto 8192, un texto de 639 tokens y 64 de salida. Datos en [results](results) y herramienta en [tools/memory/gguf_resident.py](../../tools/memory/gguf_resident.py).

## Causa

Al cargar el GGUF con `mmap`, llama.cpp reempaqueta los pesos de las capas y de `token_embd` en una copia anónima (`CPU_REPACK`), para que los kernels Q4_0 sean rápidos. El mapeo original seguía residente después de copiar, así que el mismo dato ocupaba RAM dos veces:

| Región (pico de la carga) | RSS MiB |
|---|---:|
| Mapeo del GGUF: `blk` y `token_embd` | 1438 |
| Copia reempaquetada anónima | 1407 |
| Heap y resto | ~180 |

`per_layer_token_embd` (1260 MiB en el archivo) no se duplica: solo se leen las filas que se usan, 4–5 MiB residentes.

## Resultados

Pico de memoria (`ru_maxrss`) y RSS estable durante la generación:

| Variante | Pico MiB | RSS estable MiB | Salida |
|---|---:|---:|---|
| Original | 3034 | ~3025 | referencia |
| Soltar el mapeo al terminar la carga | 2960 | 1632 | igual |
| **Soltar cada tensor al copiarlo, excepto `token_embd`** | **1971** | **1640** | igual |

- La salida es idéntica en las tres variantes (mismo hash MD5 en todas las ejecuciones).
- Frente a LiteRT-LM, con el mismo prompt en el benchmark, el pico de LiteRT-LM es 1333 MiB. El RSS estable de LimeLLM (1640 MiB) ya queda cerca.
- En prefill no hay diferencia medible: entre 147 y 178 tok/s en todas las pruebas, que se solapan.
- En generación, las seis ejecuciones de la variante final (6,5–8,0 tok/s) no difieren de las del original (6,8–8,1 tok/s) más allá del ruido térmico.

Soltar también `token_embd` durante la carga bajaría el pico hasta el RSS estable (~1640 MiB), pero no lo he medido con `ru_maxrss`. La primera prueba con esa variante mostró menos generación, pero el perfil de residencia no muestra que `token_embd` se vuelva a leer al decodificar, así que es probable que fuera ruido térmico. No lo he comprobado en condiciones controladas.

## Cambios

- `src/engine.cpp`: tras cargar el modelo, `release_mapped_file` suelta las páginas restantes del GGUF (salvo con `--disk`).
- `tools/npu/llama-release-pages.patch`: en `llama-model-loader.cpp`, tras copiar cada tensor desde el mapeo, `madvise(MADV_DONTNEED)` sobre sus páginas. Se aplica con `patch -p1` sobre `a1798caa…`. Lo enlaza `CMakeLists.txt` mediante `PATCH_COMMAND` en `FetchContent`.

Las páginas son de solo lectura y el archivo sigue en disco, así que si algo las necesita el núcleo las vuelve a leer. Por eso la salida no cambia.

## Liberar la NPU tras el prefill

La NPU solo hace el prefill. Su copia de los pesos (unos 620 MiB) y la copia de la KV para la atención seguían reservadas mientras generaba la CPU. Cada ejecución atiende una sola petición, así que `engine.cpp` llama a `edge_npu_release()` al terminar el prefill, sin opción que activar.

Medido el 25 de diciembre de 2026 en la Orange Pi 5, NPU a 300 MHz, ejecutables alternados. RSS del proceso en MiB:

| Prueba | Pico | Generando |
|---|---:|---:|
| 639 tokens, con borrador, n=2 | 2088 → 2016 | 2088 → **1466** |
| 639 tokens, sin borrador, n=2 | 1955 → 1915 | 1955 → **1331** |
| 8192 tokens, con borrador, n=1 | 2089 (medida anterior) → 2058 | – → **1438** |

- La memoria vuelve al sistema: `MemAvailable` sube en la misma cantidad.
- El pico casi no cambia, porque ocurre con la NPU cargada.
- El texto es idéntico y la velocidad no cambia más allá del ruido: con borrador 22,2 y 23,8 tok/s antes, 23,0 y 21,7 ahora; sin borrador 15,3 y 15,5 antes, 17,4 y 15,1 ahora.
- El driver tarda unos 330 ms en liberar. En el hilo principal era una pausa tras el primer token, así que se hace en otro hilo, en los núcleos que no generan.
- Un servicio con varias peticiones tendría que volver a preparar la NPU (unos 1,6 s) o no llamar a esta función.
- Comprobado también con AddressSanitizer y la NPU simulada en PC, con la atención en NPU: sin errores.

El JSON final incluye `rss_kib`, la memoria al terminar de generar.

## Limitaciones

- Medidas de una sola placa y una sola carga. La temperatura sube durante las pruebas y la velocidad de generación baja a lo largo de las rondas.
- `--disk` no se toca: allí los pesos se leen capa a capa del archivo.
- Las medidas de RSS incluyen las páginas de archivo que el proceso tiene mapeadas. LiteRT-LM se mide con la misma métrica, `ru_maxrss`.
- El parche depende de la revisión fijada de llama.cpp. Si cambia `a1798caa…`, hay que revisarlo.

## Reproducir

```bash
python3 tools/memory/gguf_resident.py --exe ./build/limellm --model models/gemma-4-E2B-it-Q4_0.gguf --file prompt.txt --output results/resident.json
```

Escribe la línea de tiempo, el RSS anónimo y el de archivo, y las regiones de mayor RSS en el pico (`results/resident.smaps.txt`).
