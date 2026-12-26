# LimeLLM · Gemma 4 E2B en Linux ARM64

Motor de inferencia local de texto e imágenes para Orange Pi 5 de 8 GB (RK3588S). C++17 sobre una revisión fijada de llama.cpp, con backend NPU propio en C++ y Rust. La CLI ejecuta un turno por proceso, envía el texto a stdout y las métricas JSON a stderr.

## Motor principal: NPU, CPU y borrador

```bash
bash tools/npu/deploy.sh    # desde el PC: compila en la placa, en /documents/edgecore/experimental/npu
# en la placa
bin/limellm-npu-exp --model /documents/edgecore/models/gemma-4-E2B-it-Q4_0.gguf --prompt 'Tu pregunta'
```

- La NPU procesa los textos largos. Los A76 generan la respuesta.
- El borrador oficial de Google acelera la escritura: entre 15 y 28 tok/s con textos cortos y la placa fresca. Con 8192 tokens o más casi no mejora.
- `--motor propio` lee y escribe con el código propio, sin llama.cpp. Lee los textos largos con NPU y CPU a la vez: con 8192 tokens, 13,5 s hasta el primer token frente a 34,7 s. En cuatro textos cortos también escribe más rápido. Ver [texto con el motor propio](docs/npu/own-text.md).
- Si falta RAM para la NPU, sigue en CPU. `--backend cpu` y `--draft off` desactivan cada parte.

Medidas y límites: [NPU](docs/npu/README.md), [textos largos](docs/npu/long-context.md), [escritura y borrador](docs/npu/writing.md), [cabeza rápida](docs/npu/fast-head.md), [expertos en SSD](docs/npu/experts.md).

### Imágenes

```bash
bin/limellm-npu-exp --model /documents/edgecore/models/gemma-4-E2B-it-Q4_0.gguf --image foto.jpg --prompt '¿Qué pone en el cartel?'
```

Necesita el archivo `mmproj-gemma-4-E2B-it-BF16.gguf` junto al modelo. Uso, medidas y límites en [imágenes con Gemma 4](docs/npu/gemma-images.md).

### Decisiones con SenseNova-Decision-4B

```bash
bin/limellm-npu-exp --model SenseNova-Decision-4B-Q4_K_M.gguf --decide peticion.json
```

Segundo modelo admitido, con texto e imágenes (`--mmproj`). No escribe: devuelve la probabilidad de cada opción de una pregunta o la caja de un objeto en una foto. Lee a 160–170 tok/s con NPU y CPU, frente a 15 de llama.cpp en CPU. Ocupa 3,6 GiB de RAM, 4,2 con imágenes. Uso, medidas y límites en [SenseNova-Decision](docs/npu/sensenova.md).

El motor nativo en Rust 0.3, solo CPU, está en la rama `rust-native`.

El resto de esta guía corresponde al paquete 0.1 para CPU. Véanse también la [variante 0.2](docs/rk3588.md), la [auditoría](docs/auditoria.md) y las [pruebas iniciales](docs/pruebas.md).

## Usar el paquete de Linux ARM64

En Ubuntu 22.04 ARM64 o compatible, extraer el paquete en una carpeta nueva. Incluye el ejecutable, los avisos de llama.cpp y las herramientas. Los pesos se descargan por separado. La primera descarga y la compilación desde fuentes requieren Internet. La inferencia funciona sin conexión.

```bash
tar -xzf limellm-0.1.0-linux-arm64.tar.gz
cd limellm-0.1.0-linux-arm64
sudo apt-get install -y curl ca-certificates python3 libstdc++6
bash tools/fetch-model.sh
MODEL=models/gemma-4-E2B-it-Q4_0.gguf
./bin/limellm --model "$MODEL" --ctx 8192 --kv q8_0 --threads 4 \
  --prompt 'Responde solo con el nombre de la capital de Colombia.'
```

Para operar completamente sin red copiar el GGUF verificado a la placa y usar su ruta con `--model`. La carpeta de modelos puede estar en el NVMe. El proyector multimodal (`mmproj`) solo hace falta para leer imágenes. El script valida el SHA-256 de la conversión [ggml-org Q4_0](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/tree/2a8538c2e2d4687953a86c422c7c623cfd022880). Si una descarga parcial no supera la verificación, apartar el archivo .part antes de reintentar.

## Compilar desde el repositorio

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake ninja-build curl ca-certificates python3 git
bash tools/fetch-model.sh
MODEL="$PWD/models/gemma-4-E2B-it-Q4_0.gguf"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLIMELLM_TEST_GGUF="$MODEL"
cmake --build build --target limellm policy_test -j2
ctest --test-dir build --output-on-failure
./build/limellm --model "$MODEL" --ctx 8192 --max-new 96 --block 128 \
  --threads 4 --kv q8_0 --prompt '¿Por qué se forman las nubes?'
```

Se necesita CMake 3.22 o posterior. Sin LIMELLM_TEST_GGUF se omite la prueba de generación. Si ya se dispone de las fuentes de llama.cpp de la revisión indicada en CMakeLists.txt, pasar `-DFETCHCONTENT_SOURCE_DIR_LLAMACPP=/ruta/absoluta/llama.cpp` para compilar sin red. Esta opción confía en la copia local. En equipos de poca RAM, usar `-j1` si el compilador se queda sin memoria.

Para compilar en Ubuntu x86-64 con destino ARM64, instalar además `g++-aarch64-linux-gnu qemu-user`, añadir `-DCMAKE_TOOLCHAIN_FILE=cmake/aarch64.cmake` en la primera configuración y elegir otro directorio de compilación. CTest usará QEMU con el sysroot ARM64. No usar tiempos de emulación como referencia de velocidad.

## Ubuntu con bibliotecas antiguas

Si el cargador indica que faltan versiones de GLIBC, GLIBCXX o CXXABI, copiar el binario estático ARM64 a la carpeta del paquete y ejecutar desde allí:

```bash
install -m 755 limellm-arm64-static bin/limellm-static
./bin/limellm-static --model models/gemma-4-E2B-it-Q4_0.gguf --prompt 'Hola'
```

Para los benchmarks usar `--exe ./bin/limellm-static`. El ejecutable original queda intacto. El enlace estático está pensado para el backend CPU integrado. Los plugins cargados mediante dlopen pueden seguir requiriendo bibliotecas compatibles.

Para reproducir el enlace en un directorio de compilación nuevo, añadir `-DBUILD_SHARED_LIBS=OFF -DCMAKE_EXE_LINKER_FLAGS="-static -pthread"` al comando CMake anterior. Comprobar con `readelf -d build/limellm` que no haya sección dinámica.

## Control del motor

| Opción | Comportamiento |
| --- | --- |
| `--model` | Un archivo local GGUF de Gemma 4 E2B IT. Cambiar de archivo selecciona la cuantización de los pesos. |
| `--prompt` o `--file` | Contenido de usuario UTF-8. La segunda opción admite documentos largos sin el límite de argumentos de la shell. |
| `--image`, `--mmproj`, `--image-tokens` | Imágenes PNG o JPEG, archivo que las interpreta y tokens por imagen (280 por defecto). Ver [imágenes](docs/npu/gemma-images.md). |
| `--ctx` | Presupuesto de 256 a 131072 tokens, incluidos formato y salida. El backend redondea la reserva física a 256. El motor respeta el límite lógico solicitado. |
| `--max-new` | Hasta 64 tokens por defecto. Si la suma excede el presupuesto se rechaza la petición completa. |
| `--block` | Lote de prefill de 1 a 512, por defecto 128. Las posiciones son absolutas y continuas. |
| `--kv` | K y V en q8_0 por defecto. También admite f16 y q4_0. Medir calidad antes de adoptar Q4. |
| `--threads`, `--big` | Cuatro hilos por defecto. La opción de afinidad exige que sysfs distinga un clúster de capacidad superior dentro del cpuset. Falla expresamente si no puede aislarlo. |
| `--reserve-mib` | Margen de admisión para SO y gastos auxiliares. Por defecto 1024 MiB. No es una reserva física. |
| `--needle 870487 --depth 50` | Prueba de recuperación con clave de seis dígitos a profundidad 0–100. Sustituye solo la entrada del usuario. |

## Medir en la Orange Pi

Desde el paquete usar `EXE=./bin/limellm`. Desde el repositorio usar `EXE=./build/limellm`. El script de medición usa Python 3 sin paquetes adicionales.

```bash
EXE=./bin/limellm
MODEL=models/gemma-4-E2B-it-Q4_0.gguf
python3 tools/bench.py --exe "$EXE" --model "$MODEL" --repeat 3 \
  --output results/base.jsonl
python3 tools/bench.py --exe "$EXE" --model "$MODEL" --recall --contexts 8192 \
  --output results/recuperacion-8k.jsonl
```

El segundo comando llena 8168 tokens con la plantilla, registros distractores, la clave y la pregunta, y reserva 24 tokens de salida. Ejecuta tres peticiones independientes. Cuando la memoria y la temperatura lo permitan, continuar por etapas.

```bash
python3 tools/bench.py --exe "$EXE" --model "$MODEL" --recall \
  --contexts 16384 32768 65536 131072 --repeat 3 --kv q8_0 \
  --output results/recuperacion-larga.jsonl
```

Los registros se añaden al final del archivo. Usar rutas distintas al cambiar la configuración. El proceso devuelve error si falta una medición o si alguna respuesta difiere de la clave. Cada ejecución lee el modelo para calcular su hash antes de medir, lo que puede calentar la caché de archivos. Para tiempo de arranque frío ejecutar la CLI directamente tras arrancar el sistema. No usar `--ctx 131072` con una pregunta corta como prueba de recuperación.

## Cómo interpretar los registros

* `setup_ms` incluye inicialización, carga, preparación del prompt y creación del contexto. `ttft_ms` mide desde la entrada al motor hasta el primer token emitido. `prefill_tps` cuenta tokens de entrada por segundo de prefill sincronizado. `generation_tps` usa los intervalos entre el primero y el último token emitido y es nulo si faltan intervalos.
* `kv_estimated_bytes` corresponde a los tensores K/V. `kv_with_aux_bytes` viene del backend e incluye auxiliares de rotación. `compute_bytes` informa buffers temporales. `peak_rss_kib` procede de getrusage. No sumar RSS y tamaños de buffers.
* `evaluated_tokens` cuenta entradas procesadas por el grafo. Si se llega al límite de salida el último token emitido no requiere otra evaluación. `needle_record_token` es el índice del inicio del registro objetivo, contado desde cero.
* `peak_c` contiene máximos por zona térmica muestreada cada medio segundo o null si no hay sensores expuestos. La comparación exacta solo elimina espacios exteriores. Un acierto aislado no mide robustez general.
