# Medir LiteRT-LM frente a EdgeCore CPU

Script: [bench.py](bench.py). Solo biblioteca estándar de Python 3.11 o posterior, y Linux, porque usa `os.wait4` para leer el pico de memoria de cada proceso.

Compara el mismo texto en dos lados:

- `litert-lm run` con un archivo `.litertlm` de Gemma 4 E2B.
- EdgeCore con backend CPU y sin borrador (`--backend cpu --draft off`), usando el GGUF Q4_0.

No mide la NPU. LiteRT-LM no tiene backend NPU en Linux según su documentación, así que esta prueba responde solo a la pregunta de CPU.

## Preparar la placa

Instalar el CLI en la Orange Pi (Python 3.11 o posterior):

```bash
python3 -m pip install --upgrade litert-lm
litert-lm --help
litert-lm run --help
```

Si `pip` no encuentra una rueda para Linux ARM64, la prueba no se puede ejecutar con el CLI. Habría que compilar desde fuentes, que es otro paso.

Descargar el modelo de LiteRT-LM:

```bash
litert-lm run --from-huggingface-repo=litert-community/gemma-4-E2B-it-litert-lm gemma-4-E2B-it.litertlm --prompt="hola"
```

Esa primera ejecución ya descarga el archivo. Después, usar la ruta local.

## Ejecutar

Desde la carpeta del repositorio, con el GGUF y el ejecutable ya en la placa:

```bash
python3 tools/litertlm/bench.py \
  --model /ruta/gemma-4-E2B-it.litertlm \
  --our-exe ./build/edgecore \
  --our-model models/gemma-4-E2B-it-Q4_0.gguf \
  --repeat 3 \
  --output results/litertlm.jsonl
```

Opciones útiles:

- `--litert-arg` pasa una opción extra a `litert-lm run`, p. ej. `--litert-arg=--speculative-decoding=on`. Se puede repetir. Los hilos ya se fijan con `--threads`, así que no repetir `--cpu-thread-count`.
- `--chars` cambia la longitud del texto. El valor por defecto (2300 caracteres) da unos 576 tokens en español con el tokenizador de Gemma.
- `--max-new` fija el máximo de tokens generados. Por defecto 64.
- Sin `--our-exe`, el script solo mide LiteRT-LM.

Cada ejecución escribe una línea JSON en el archivo de salida. El texto se guarda en `prompt-litertlm.txt`, junto al archivo de salida.

## Qué se compara

| Campo | Significado |
| --- | --- |
| `wall_s` | Tiempo total del proceso, incluida la carga del modelo. |
| `ttft_observed_s` | Solo LiteRT-LM. Tiempo hasta el primer byte de salida, desde el arranque del proceso. Si el CLI guarda la salida hasta el final, este valor será igual a `wall_s`. |
| `peak_rss_kib` | Pico de memoria del proceso. |
| `metrics.ttft_ms`, `metrics.prefill_tps`, `metrics.generation_tps` | Solo EdgeCore. Lo que informa el propio motor. |
| `peak_c` | Temperatura máxima por zona térmica durante la ejecución. |

Límites que hay que tener en cuenta antes de sacar conclusiones:

- El CLI de LiteRT-LM no documenta métricas de prefill ni de decodificación en `run`. Sin esos números no se puede separar el prefill de la generación en su lado. Solo se compara el tiempo total y, si el CLI emite salida en streaming, el primer byte.
- Los tokenizadores de los dos motores pueden contar distinto. Por eso el texto es el mismo, pero los recuentos de tokens no tienen por qué coincidir.
- Los pesos no son idénticos. EdgeCore usa GGUF Q4_0 de ggml-org, y LiteRT-LM usa su propio `.litertlm`. Anotar la cuantización de cada uno al publicar resultados.
- El script no controla la temperatura. Como en las medidas de la NPU, dejar enfriar la placa entre ejecuciones largas y anotar los picos.
- Antes de comparar, comprobar en `litert-lm run --help` que no hay una opción de benchmark o de estadísticas. Si la hay, añadirla con `--litert-arg`.

## Interpretar

La referencia útil es EdgeCore con `--backend cpu` medido el mismo día, en la misma placa. Las cifras de [docs/npu/README.md](../../docs/npu/README.md) sirven de orientación, pero se midieron con otros ejecutables. Si LiteRT-LM tarda claramente menos en `wall_s` con la misma salida, merece una prueba más completa. Si tarda igual o más, la CPU no ofrece ventaja, y la NPU sigue siendo la única vía de aceleración del prefill.
