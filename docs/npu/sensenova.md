# SenseNova-Decision-4B

Medido el 25 de diciembre de 2026 en la Orange Pi 5 (RK3588S, 8 GB), 4 hilos en los A76. **La NPU estaba a 300 MHz de 1000 en todas las pruebas.**

[SenseNova-Decision-4B](https://huggingface.co/sensenova/SenseNova-Decision-4B-GGUF) (Apache 2.0, base Qwen3.5) no escribe texto: lee una situación y unas preguntas y devuelve la probabilidad de cada opción, o la caja de un objeto en una imagen. LimeLLM admite **texto e imágenes fijas** (PNG y JPEG). El vídeo se rechaza con un error claro.

## Uso

```bash
bin/limellm-npu-exp --model SenseNova-Decision-4B-Q4_K_M.gguf --decide peticion.json   # un archivo
bin/limellm-npu-exp --model SenseNova-Decision-4B-Q4_K_M.gguf --decide -               # una petición JSON por línea
```

```json
{"state": "El paquete está intacto. El pedido va a Cali y la etiqueta dice Bogotá.",
 "questions": {"ruta": {"type": "choice", "instructions": "¿Qué se hace con el paquete?",
   "criteria": {"enviar": "Sigue su camino", "revisar": "Lo revisa una persona"}}}}
```

- Tipos de pregunta: `choice` (hasta 255 opciones), `score` (1 a 10 niveles), `noul` (probabilidad de que algo sea cierto) y, con una imagen, `box` (dónde está un objeto).
- Con `--decide -` el modelo se carga una sola vez. Una petición errónea devuelve `{"error": …}` y no detiene el proceso.
- `--ctx` es la longitud máxima de cada pregunta (8192 por defecto). `--backend cpu` no usa la NPU. `--npu-mib` limita su memoria: lo que no quepa va a la CPU (con 2000 MiB, 55 tok/s).
- Archivo probado: `SenseNova-Decision-4B-Q4_K_M.gguf`, 2.762.724.576 bytes, SHA-256 `d006bb664c707d8a1093708941523edfb1ae96e82b858dca798567042dbf55f4`.

### Con imágenes

Hace falta el archivo `mmproj` del mismo repositorio (672 MB). Sin él, el motor carga y funciona como antes.

```bash
bin/limellm-npu-exp --model SenseNova-Decision-4B-Q4_K_M.gguf --mmproj mmproj-SenseNova-Decision-4B-F16.gguf --decide peticion.json
```

```json
{"assets": {"camara": {"path": "/ruta/foto.jpg"}},
 "state": "Imagen de la entrada: camara",
 "questions": {"abierta": {"type": "noul", "instructions": "¿Está abierta la puerta?"},
               "persona": {"type": "box", "instructions": "la persona más cercana"}}}
```

- `assets` da nombre a cada imagen y los textos la citan por ese nombre. En vez de `path` admite `data_base64` y `format`, como el programa oficial. `path` es un añadido de LimeLLM: quien pueda enviar peticiones puede hacer que lea cualquier imagen del disco, así que no conviene exponerlo a desconocidos.
- También admite la forma `images`, una lista de URL `data:` o rutas, con `<image>` en el sitio de cada una. Ahí la caja se pide con `bbox`. No descarga nada de Internet.
- Las cajas van de 0 a 1 respecto al ancho y al alto de la imagen, con la confianza del modelo.
- Las fotos JPEG se giran según su etiqueta EXIF. Las cajas se refieren a la foto ya girada.
- Un token cubre 32 × 32 píxeles. `--image-tokens` (64 a 1600, 1600 por defecto) limita los de cada imagen. **Es el ajuste que más cambia la velocidad.** Las que se pasan se reducen; las muy pequeñas se amplían a 64.
- Límites: 16 MiB por imagen y 32 MiB por petición en base64, 50 megapíxeles, y un lado no más de 200 veces el otro.
- Archivo probado: `mmproj-SenseNova-Decision-4B-F16.gguf`, SHA-256 `8f2f44450bbca8f9e5bbc14536eb5da2447fea761cd2e236be4d4d0512a96d34`.

## Resultado

| | llama.cpp, CPU | LimeLLM, solo CPU | **LimeLLM, NPU y CPU** |
|---|---:|---:|---:|
| Lectura, tok/s | 14,9 | 23,9 | **160–170** |
| Una pregunta de 242 tokens | 16 s | 10 s | **1,5–1,8 s** |
| Pico de RAM, GiB | 2,55 | 3,5 | 3,6 |

- La carga tarda entre 6 y 12 s con el archivo en la caché de disco y hasta 28 s sin ella. Solo se paga al arrancar.
- Un texto de 1203 tokens se lee a unos 163 tok/s y uno de 3923 a 119: la atención crece con el cuadrado.
- La velocidad la limita la NPU. Dos de sus tres núcleos están ocupados el 94 % del tiempo.
- Cuesta 1 GiB más que llama.cpp porque los pesos pasan de 4 a 8 bits, que es lo que admite la NPU. Hacen falta unos 4,2 GiB libres. Si no los hay, se niega a cargar en vez de agotar la memoria. No cabe a la vez que Gemma con holgura.

### Imágenes

Tiempo de codificar una imagen, con la NPU a 300 MHz:

| Imagen | Tokens | NPU y CPU | Solo CPU |
|---|---:|---:|---:|
| 320 × 256 | 80 | **0,44 s** | 1,5 s |
| 500 × 281 | 144 | **0,66 s** | |
| 1280 × 720 | 880 | **7,4 s** | 17,9 s |
| 1920 × 1440, al tamaño máximo | 1564 | **21,5 s** | |
| La misma con `--image-tokens 256` | 234 | **1,4 s** | |

- La imagen se codifica una vez aunque tenga varias preguntas. Después **cada pregunta relee todo**, imagen incluida, a 150–170 tok/s: la atención de este modelo mira hacia delante y hacia atrás, y lo leído depende de la pregunta. Con una foto de 1564 tokens, cada pregunta añade unos 11 s; con `--image-tokens 256`, unos 2 s.
- En las fotos grandes el tiempo crece casi con el cuadrado de los tokens: manda la atención, que va en CPU.
- La carga llega a 42 s sin caché de disco. RAM: 4,2 GiB de pico, 0,5 más que solo con texto. Hacen falta unos 4,6 GiB libres para cargar las dos partes.

## Acierto

Comparado con el grafo Qwen3.5 de llama.cpp y el mismo GGUF. La referencia (`benchmarks/npu/decision_ref.cpp`) necesita un parche de una línea para saltarse los tensores de imagen (`tools/npu/llama-decision-ref.patch`); el motor no:

| Prueba | Preguntas | Respuestas distintas | Diferencia máxima de probabilidad |
|---|---:|---:|---:|
| Las 13 peticiones de ejemplo oficiales | 19 | 0 | 0,0010 |
| Ocho longitudes entre 242 y 262 tokens y un texto de 1203 | 9 | 0 | 0,0009 |

| Once con cinco imágenes (de 80 a 880 tokens), cuatro de ellas cajas | 11 | 0 | 0,081 |
| Cinco con una imagen de 1564 tokens, dos de ellas cajas | 5 | 0 | 0,002 |
| Las mismas con `--image-tokens 256` | 5 | 0 | 0,007 |

- Las cajas coinciden con las de llama.cpp entre un 95 y un 99 % (intersección entre unión).
- La diferencia de 0,081 es una pregunta dudosa: «¿es de noche?» sobre un paisaje, 0,71 frente a 0,79. Las demás no pasan de 0,007. Con imágenes el motor es menos exacto que con texto porque pasa a 8 bits los valores intermedios del codificador (parecido medio con los de llama.cpp: 0,990 a 0,998). Un umbral ajustado al milímetro puede cambiar de lado.
- El propio llama.cpp varía unas 0,0004 según cómo empaquete los pesos.
- Ambos usan el mismo código de `src/decision.hpp` para montar el texto, así que esta tabla valida el cálculo, no el formato. El formato se escribió siguiendo el programa oficial y tiene su propia prueba.
- El texto de 3923 tokens solo se comprobó por coherencia: da la misma respuesta que los cortos.
- Son pocas preguntas y casi todas con respuesta clara. Con probabilidades muy igualadas, una diferencia de una milésima podría cambiar la elección.

## Cómo funciona

`src/qwen35` calcula el modelo sin el grafo de llama.cpp, que solo aporta el tokenizador y los metadatos.

1. El texto se corta en teselas de 64 u 80 tokens que recorren las 32 capas a la vez, unas detrás de otras. 24 capas son Gated DeltaNet, que necesita el estado de la tesela anterior. 8 son atención completa, que las espera todas.
2. **NPU:** todos los productos de matrices, en INT8 y repartidos entre sus tres núcleos.
3. **CPU:** DeltaNet, atención, convoluciones, normas y SwiGLU. Los hilos libres preparan la corrección de precisión.
4. **Precisión:** en cada token, hasta cuatro valores mucho mayores que el resto estropean la escala INT8. Se apartan y la CPU suma su parte con los pesos exactos de esa columna.
5. **Fallos:** la primera vez que la NPU calcula cada matriz se comprueban 12 celdas contra la CPU. Si algo falla, avisa y la CPU sigue con el mismo resultado. Probado provocando un error de ejecución y datos corruptos.

Las imágenes pasan antes por `src/qwen35/vision.hpp`, un codificador de 24 capas con el mismo reparto:

1. **Tamaño:** `src/image.hpp` descodifica con wuffs, que viene con llama.cpp, y reescala igual que Pillow, byte a byte. Otro reescalado cambia las respuestas.
2. **NPU:** proyecciones y redes densas, en INT8, en un espacio de direcciones propio: cada uno llega a 4 GiB y el texto casi llena el suyo.
3. **CPU:** la atención de todos los parches con todos, en INT8 con instrucciones SDOT (`src/qwen35/attention.hpp`). En la NPU no compensa: devuelve las puntuaciones en 32 bits y se va el tiempo en copiarlas.
4. **Precisión:** aquí hay más valores extremos que en el texto. Se apartan hasta 32 por parche, no 4.

Ayudar a la NPU con parte de los productos en CPU era más lento: ambas leen los mismos pesos y se quitan ancho de banda.

## Pruebas

- `tests/qwen35/kernels.cpp`: operaciones frente a su cálculo directo.
- `tests/qwen35/decision.cpp`: formato de peticiones y respuestas.
- `tests/qwen35/image.cpp`: lectura de PNG y JPEG, archivos dañados, giros EXIF y reescalado idénticos a los de Pillow.
- `tests/qwen35/vision.cpp` y `tests/qwen35/model.cpp`: un codificador y un modelo aleatorios pequeños deben dar el mismo resultado exacto con cualquier número de teselas en curso, en CPU, en NPU y mezclando ambas. La segunda detecta un error real que hubo: con más de unos 600 tokens, una tesela adelantada pisaba datos de atención que otras aún leían.
- Pasan en la placa y en PC con la NPU simulada. Las de los dos modelos, también con AddressSanitizer, UBSan y ThreadSanitizer.

## Pendiente

- Vídeo y localización en el tiempo.
- NPU a su frecuencia normal: es el límite actual, así que debería notarse. Sin medir.
