# Imágenes con Gemma 4 E2B

Medido el 25 de diciembre de 2026 en la Orange Pi 5 (RK3588S, 8 GB), 4 hilos en los A76. **La NPU estaba a 300 MHz de 1000 en todas las pruebas.**

Gemma 4 E2B puede leer fotos, capturas y documentos y responder por escrito. LimeLLM calcula la parte de imágenes con su propio codificador (`src/gemma4/vision.hpp`), en NPU y CPU. El audio y el vídeo no están admitidos.

## Uso

Hace falta el archivo de imágenes del modelo, `mmproj-gemma-4-E2B-it-BF16.gguf` (987 MB). Si está junto al modelo se encuentra solo. Si no, se indica con `--mmproj`.

```bash
bin/limellm-npu-exp --model gemma-4-E2B-it-Q4_0.gguf --image recibo.png --prompt '¿Cuál es el total?'
bin/limellm-npu-exp --model gemma-4-E2B-it-Q4_0.gguf --image antes.jpg --image despues.jpg --prompt '¿Qué ha cambiado?'
```

- Admite PNG y JPEG. Las fotos de móvil guardadas de lado se giran según su etiqueta EXIF.
- `--image` se puede repetir. El texto va en `--prompt`, `--file` o `--question`. Con `--needle` no se usa.
- `--image-tokens` (70 a 1120, 280 por defecto) es el máximo de tokens por imagen. **Es el ajuste que más cambia el tiempo.** Los valores para los que Google entrenó el modelo son 70, 140, 280, 560 y 1120. Un token cubre 48 × 48 píxeles de la imagen ya ajustada.
- La imagen se ajusta siempre a ese presupuesto, también si es pequeña. Es lo que hace el programa oficial.
- `--kv-cache` guarda lo leído. Otra pregunta sobre la misma imagen no la vuelve a codificar. Si algo externo corta ese archivo, el programa se cierra con un fallo de llama.cpp, también con texto: hay que borrarlo.
- `--backend cpu` codifica sin NPU. `--npu-mib` limita la memoria de la NPU.
- Límite: 50 megapíxeles por imagen.
- Archivo probado: SHA-256 `b23366bec60eda708aa54816c8f72dfdfedd5c5ccbe4e7db500aa7724bd14b20`. El `mmproj` de otro modelo se rechaza con un error.

## Resultado

Tiempo de codificar una imagen, según `--image-tokens`:

| Presupuesto | Tokens reales | NPU y CPU | Solo CPU |
|---|---:|---:|---:|
| 70 | 60–65 | **0,3–0,4 s** | |
| 140 | 126 | **0,6–0,7 s** | |
| 280, por defecto | 260–270 | **1,8–2,2 s** | 4,4–4,5 s |
| 560 | 522–532 | **6,2–6,7 s** | |
| 1120 | 1080 | **24 s** | |

Petición completa, con el modelo en la caché de disco:

| | Hasta la primera palabra | Pico de RAM |
|---|---:|---:|
| Texto de 311 tokens, sin imagen | 5,1 s | 1,93 GiB |
| Una imagen y una pregunta, 280 tokens | **4,9–5,9 s** | 1,94–2,14 GiB |
| Dos imágenes, 560 tokens | 9,5 s | 2,25 GiB |
| Una imagen a 1120 tokens | 31 s | |
| Otra pregunta sobre la misma imagen, con `--kv-cache` | 3,7 s | 1,93 GiB |

- Sin caché de disco, la primera ejecución tarda unos 28 s.
- La escritura va a 10–14 tok/s y baja a unos 7 con la placa caliente.
- Sin imagen el texto es idéntico al de la versión anterior y la velocidad no cambia más allá del ruido.

## Exactitud

Comparado con llama.cpp (`mtmd`), el mismo GGUF y las mismas imágenes. La referencia se calcula en un PC con `benchmarks/npu/gemma_ref.cpp`. El parecido es el coseno entre los valores de cada token:

| Imagen | Tokens | Parecido medio | Peor token |
|---|---:|---:|---:|
| Gráfico de barras, 1000 × 640 | 260 | 0,9997 | 0,998 |
| Figuras de colores, 320 × 120 | 270 | 0,9996 | 0,996 |
| Recibo, 600 × 900 | 260 | 0,9998 | 0,998 |
| Escena con un cartel, 1920 × 1440 | 266 | 0,9988 | 0,981 |
| Periódico escaneado, 640 × 488 | 266 | 0,9942 | 0,487 |
| Gráfico, con 70 tokens | 60 | 0,9997 | 0,999 |
| Figuras, con 70 tokens | 65 | 0,9997 | 0,999 |
| Recibo, con 1120 tokens | 1080 | 0,9998 | 0,997 |

- En el periódico unos pocos tokens del fondo se apartan mucho. No es solo cosa de los 8 bits: si se suma a la foto un ruido de un nivel de color de 255, llama.cpp se aparta de sí mismo otro tanto (media 0,992, peor 0,394). Esos tokens son inestables en el propio modelo.
- Seis preguntas a 280 tokens, cinco con una imagen y una con dos, dieron **el mismo texto** que llama.cpp. A 70 y a 1120 tokens se probó una pregunta en cada caso: los datos coinciden y cambia alguna palabra o el formato.
- Son pocas imágenes y casi todas hechas para la prueba. No es una medida de calidad del modelo.

## Cómo funciona

1. **Tamaño:** `src/image.hpp` descodifica, gira y reescala igual que Pillow, y elige el tamaño con la fórmula de transformers.
2. **A la vez:** la imagen se codifica mientras se carga el modelo de texto. Con una imagen a 280 tokens la espera queda oculta. Con más imágenes o más tokens se nota la diferencia. Si la RAM va justa, se hace antes de cargar el texto.
3. **NPU:** las proyecciones y las redes densas de los 16 bloques, en INT8, en su propio espacio de direcciones. Google entrenó estas matrices con rangos fijos de entrada y salida, y el motor los respeta.
4. **CPU:** la atención de todos los parches con todos, las normas y la reducción de 3 × 3 parches a un token. La atención es la causa de que el tiempo crezca casi con el cuadrado de los tokens.
5. **Precisión:** se apartan hasta 4 valores extremos por parche, y 16 en la última matriz de cada bloque. Apartar 16 o 32 en todas mejora poco y cuesta entre un 40 y un 160 % más de tiempo.
6. **Texto:** los tokens de la imagen entran en la lectura normal, en NPU o CPU según la longitud. Al terminar de codificar se devuelve la memoria del codificador.

## Pruebas

- `tests/gemma4/vision.cpp`: un codificador pequeño con pesos aleatorios frente a una versión directa en F32, y el mismo resultado exacto con cualquier reparto entre NPU y CPU.
- `tests/qwen35/image.cpp`: giros EXIF iguales a los de Pillow, archivos cortados y tamaños de la fórmula oficial.
- `benchmarks/npu/vision_check.cpp`: tiempos y parecido con la referencia, en la placa.
- Pasan en la placa y en PC con la NPU simulada, también con AddressSanitizer, UBSan y ThreadSanitizer (la del codificador) y con AddressSanitizer y UBSan (la de archivos).

## Pendiente

- Vídeo y audio. El archivo `mmproj` trae también el codificador de audio, que no se usa.
- NPU a su frecuencia normal. Sin medir.
