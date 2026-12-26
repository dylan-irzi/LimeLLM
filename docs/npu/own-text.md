# Texto de Gemma 4 con el motor propio

`--motor propio` lee y escribe con el código de `src/gemma4`, sin llama.cpp: carga del GGUF, tokenizador, las 35 capas, memoria de la conversación (KV), borrador y elección del token. Los textos largos los lee con NPU y CPU a la vez; la respuesta la escriben los A76. El motor por defecto sigue siendo `llama`.

```bash
bin/limellm-npu-exp --motor propio --model gemma-4-E2B-it-Q4_0.gguf --prompt 'Tu pregunta'
# documento largo: la primera vez se lee y se guarda; después solo se lee la pregunta
bin/limellm-npu-exp --motor propio --model gemma-4-E2B-it-Q4_0.gguf --file informe.txt --question '¿Qué concluye?' --kv-cache informe.kv
```

- `--backend auto` (por defecto) usa la NPU cuando quedan 320 tokens o más por leer. Con menos, la CPU acaba antes de que la NPU cargue las matrices (1,6–1,8 s). `hybrid` la fuerza y `cpu` la desactiva.
- Necesita unos 600 MiB libres además de la reserva, y `--npu-mib` de 600 o más. Desde 1024 tokens, 69 MiB más y otros 3 KiB por token de contexto: unos 720 MiB en total con 16384. Si no los hay, avisa y lee con la CPU.
- El borrador y la cabeza rápida se buscan igual que con `llama` ([escritura](writing.md), [cabeza rápida](fast-head.md)).

## Medidas

Orange Pi 5, 25-12-2026, cuatro hilos A76, los dos motores con borrador y cabeza rápida, NPU a 300 MHz, empezando a 62–63 °C. Datos en [own-text.jsonl](results/own-text.jsonl), filas `lectura_npu` (llama), `atencion_npu` (`ahora` es el motor propio actual y `antes`, con la atención en la CPU), `giro` (`antes` es sin TurboQuant) y `escritura_int8`.

**Leer un documento por primera vez**, contexto lleno, 60 tokens de respuesta. Una ejecución por caso, y la media de dos en el propio con 4036:

| | llama (NPU) | propio (NPU) |
|---|---|---|
| 4036 tokens, lectura | 14,7 s (275 tok/s) | **6,5 s** (623 tok/s) |
| 8132 tokens, lectura | 30,7 s (265 tok/s) | **12,3 s** (659 tok/s) |
| 8132 tokens, hasta el primer token | 34,7 s | **13,5 s** |
| 16324 tokens, lectura | 66,3 s (246 tok/s) | **27,5 s** (593 tok/s) |
| 16324 tokens, hasta el primer token | 70,6 s | **28,8 s** |
| Escritura con 4036 / 8132 / 16324 tokens | 16,6 / 11,7 / 6,8 tok/s | **17,0 / 17,8 / 10,3 tok/s** |
| RAM máxima con 8132 tokens | **2,0 GiB** | 2,2 GiB |

La lectura propia incluye cargar las matrices en la NPU (1,6–1,8 s); en `llama` esa carga va en la preparación. El tiempo hasta el primer token lo incluye todo. Con la CPU sola, el motor propio tardaba 28,8 s en leer 3949 tokens. Otra pregunta sobre el mismo documento con `--kv-cache`: 1,5 s hasta el primer token.

**Escribir**, 128 tokens por texto, orden alternado. Las dos cifras son las dos rondas:

| Escritura, tok/s | llama | propio | Diferencia de medias |
|---|---|---|---|
| Código en Python | 23,1 / 22,2 | **30,3 / 26,7** | +26 % |
| Correo formal | 22,4 / 22,4 | **26,1 / 24,2** | +12 % |
| Explicación técnica | 17,8 / 17,7 | **22,0 / 21,9** | +24 % |
| Cuento | 16,6 / 15,6 | **19,7 / 17,9** | +17 % |

- Hasta el primer token con textos cortos: 1,3–1,4 s frente a 2,4–2,6 s.
- RAM máxima con textos cortos: entre 1,4 y 1,8 GiB en los dos motores.
- La temperatura pesa mucho: con la placa caliente todo baja.
- No se ha medido con más de 16384 tokens.

## Un solo tipo: INT8 con una escala por fila

Las matrices de la NPU, las activaciones y la KV usan el mismo formato: valores INT8 y una escala por fila. Lo que escribe la lectura con NPU es lo que consulta la CPU al escribir, sin copias ni conversiones. Los pesos con los que escribe la CPU siguen en Q4_0, porque ahí manda la velocidad de la RAM.

La KV de llama.cpp en Q8_0 lleva una escala cada 32 valores. Con una por fila mandaban las dimensiones que en este modelo siempre son grandes, de 4 a 11 veces la media, y las demás perdían precisión. `typical.hpp` guarda el tamaño típico de cada dimensión (8 KB, medido una vez con cuatro textos): se divide por él al guardar y se compensa al leer. El resultado exacto no cambia, solo el redondeo.

Comparado con la misma red y la KV sin redondear (F32), 1024 tokens, KL en 128 posiciones:

| KV | KL | Mismo token más probable | Error del estado final |
|---|---|---|---|
| Q8_0 | 0,0040 | 95,3 % | 4,7 % |
| INT8 por fila, sin igualar | 0,0082 | 96,1 % | 6,7 % |
| **INT8 por fila, igualada** | **0,0032** | **97,7 %** | **4,0 %** |

La atención tarda menos de la mitad que con Q8_0. Al escribir un token, ms por lote sin contar la elección:

| Tokens en memoria | Atención Q8_0 | Atención INT8 | Lote completo Q8_0 | Lote completo INT8 |
|---|---|---|---|---|
| 64, lote de 1 | 1,6 | **0,7** | 46–49 | 44–45 |
| 64, lote de 4 | 3,0–3,6 | **1,1–1,2** | 67–78 | 65–66 |
| 3000, lote de 1 | 10,6 | **3,8** | 75 | **52** |
| 3000, lote de 4 | 32,0 | **11,1** | 125 | **87** |

Las filas de 3000 son una sola ejecución de cada uno.

**Probado y descartado: pesos INT4 compartidos.** El producto INT4×INT4 de la NPU es exacto y rápido, pero exige una escala por fila también en los pesos. Con esos pesos, el KL sube a 0,29–0,39 y el token más probable solo coincide en el 71–75 %. Con el giro de TurboQuant mejora, pero no basta (ver abajo).

## Lectura con NPU

El texto se corta en teselas de 64 u 80 tokens que recorren las 15 capas con KV propia unas detrás de otras (`reader.hpp`, con el planificador de SenseNova): mientras la NPU multiplica las matrices de una, la CPU hace la atención, las normas y las puertas de las demás. En cada capa, una tesela solo espera a que las anteriores hayan escrito su KV. Las otras 20 capas solo se calculan para el último token.

Los pesos y las activaciones se giran antes de pasar a INT8 (siguiente apartado), y cada producto cuesta una sola pasada de la NPU.

- Los productos INT8 son exactos: con NPU, sin ella y cortando el texto por cualquier sitio salen los mismos bits.
- Se comprueban 12 celdas de cada matriz en el primer uso, y dos por núcleo en cada producto de la atención. Si la NPU falla, sigue la CPU con los mismos pesos y el mismo resultado.
- La NPU trabaja el 70–80 % del tiempo con 1024 tokens y el 78–88 % entre 3000 y 16384. Con la atención global en la CPU, solo el 55 % con 8192 tokens.
- Medido con la NPU a 300 MHz, que es como está la placa. Llega a 1000 MHz.

### Atención global en la NPU

En las tres capas globales con KV propia (4, 9 y 14) cada token mira todos los anteriores, y ese trabajo crece con el texto. Desde 1024 tokens lo hace casi todo la NPU (`npu_attention.hpp`):

1. Las claves se dividen en bloques fijos de 1024 posiciones. El bloque del propio token, aún sin acabar, lo calcula la CPU. Los anteriores ya no cambian y van a la NPU, un bloque por núcleo.
2. La NPU multiplica las claves por las consultas, la CPU hace la exponencial y pasa los pesos a INT8, y la NPU los multiplica por los valores. Los pesos van en dos pasadas, el valor y su resto.
3. La CPU une los bloques en orden.

Qué bloques ve un token solo depende de su posición. Por eso el resultado sigue sin depender de cómo se corte el texto ni de si hay NPU.

Usa 69 MiB más 3 KiB por token de contexto, dentro de `--npu-mib`. Si no caben, el mismo cálculo se hace en la CPU.

Leer un documento completo con el motor, incluida la carga de las matrices. Con 8132 y 16324 es una sola ejecución de cada uno:

| Tokens | Atención en la CPU | Atención en la NPU | |
|---|---|---|---|
| 1988 (media de dos) | 4,1 s | 4,0 s | igual |
| 4036 (media de dos) | 7,0 s | **6,5 s** | −8 % |
| 8132 | 16,6 s | **12,3 s** | −26 % |
| 16324 | 47,9 s | **27,5 s** | −42 % |

La precisión es parecida. KL frente a leer con la CPU en Q4_0, últimas 128 posiciones de 2560 tokens, en tres textos: 0,0037 / 0,0037 / 0,0043 con la atención en la CPU y 0,0039 / 0,0034 / 0,0049 con ella en la NPU. No está medido con textos más largos, pero con 8172 tokens encuentra la clave escondida a mitad del documento.

**Un fallo de RKNN que hay que evitar:** si un mismo contexto alterna dos vistas de una reserva con distinto desplazamiento, calcula siempre con la primera y no avisa. Lo detectó la comprobación de celdas. Cada bloque tiene ahora su propia reserva.

## TurboQuant

[TurboQuant](https://arxiv.org/abs/2504.19874) (Google Research) gira cada vector con una matriz ortogonal al azar antes de cuantizarlo. El giro reparte los valores extremos entre todas las dimensiones, y entonces basta una escala por vector. Aquí sirve para los pesos y las activaciones de la NPU: si las filas de W y la entrada x se giran igual, W·x no cambia. El paper no prueba pesos ni mide velocidad de atención; eso es nuestro. En lugar de su matriz densa se usan signos fijos y una transformada de Hadamard (`turn`, en `src/qwen35/kernels.hpp`), que cuesta K·log K sumas. Los pesos se giran al cargar.

KL frente a leer con la CPU, 128 posiciones de cada texto. Velocidad con 1024 tokens:

| | tok/s | Documentación | Otra parte | Código C++ | Texto repetitivo | Media |
|---|---|---|---|---|---|---|
| Dos pasadas INT8, valor y resto (antes) | 542–573 | 0,0093 | 0,0027 | 0,0081 | 0,0005 | 0,0051 |
| Una pasada, sin giro | 804–922 | 0,0236 | 0,0043 | 0,0105 | 0,0007 | 0,0098 |
| **Una pasada, con giro** | **821–862** | **0,0076** | **0,0033** | **0,0059** | **0,0009** | **0,0044** |

La precisión es la de dos pasadas con la mitad de trabajo para la NPU. Leer un documento completo con el motor, incluida la carga de las matrices, que tarda unos 0,2–0,3 s más por girar los pesos:

| Tokens | Dos pasadas | Con el giro | |
|---|---|---|---|
| 1988 (media de dos) | 4,9 s | **3,9 s** | −19 % |
| 4036 (media de dos) | 8,8 s | **7,0 s** | −20 % |
| 8132 | 19,2 s | **16,6 s** | −14 % |
| 16324 | 51,8 s | **47,9 s** | −8 % |

Medido con la atención global todavía en la CPU, que era el límite con textos largos. La escritura no cambia: no usa la NPU.

**Probado y descartado:**

- **KV en 4 bits.** El giro funciona: con 6000 tokens, el KL frente a K y V sin cuantizar baja de 0,27 a 0,012. Nuestro INT8 da 0,0026. Pero al escribir solo ahorra entre 0,4 y 2,3 ms por lote, porque SDOT hace las mismas multiplicaciones con 4 bits que con 8. Solo se lee menos RAM, y con 4000 tokens la KV ocupa 27 MiB.
- **Pesos INT4 girados.** El KL baja de 0,31 a 0,19 en las 15 capas que lee la NPU. Sigue siendo demasiado.
- **Cribar claves con códigos de 1, 2 o 4 bits** y afinar solo las que pueden pesar. La atención está repartida: para no perder precisión hay que leer el 94 % de las claves.

## Borrador

Propone hasta 3 tokens (`--draft-max`) y el modelo los comprueba en un lote. Deja de proponer cuando la probabilidad de acertar todo lo propuesto baja de 0,4. Con las trazas de cuatro textos, valores entre 0,3 y 0,5 dan casi lo mismo. Un lote de 4 cuesta 1,5 veces lo que un token, porque el tiempo lo marca leer los pesos de la RAM.

El texto es idéntico con y sin borrador. Para eso, el cálculo de un token no puede depender del lote en el que va:

- Los productos multiplican en el mismo orden con cualquier número de filas.
- La atención suma las claves en tramos fijos según su posición y los une en orden. Antes el reparto dependía del lote y del hilo que acabase primero: con 1211 tokens los estados variaban y el texto cambiaba.

## KV en disco

`--kv-cache RUTA` guarda la memoria del documento tras leerlo. En la siguiente petición se reutiliza el principio que coincida, token a token, y se lee el resto. Las imágenes se reconocen por su contenido.

- 27 MiB con 4029 tokens.
- Las capas locales solo guardan las últimas 2560 posiciones. Si el texto cambia cerca del principio, se vuelve a leer entero.
- Lleva una suma de comprobación. Un archivo cortado, dañado o de otro modelo se descarta y se recalcula.
- Si la ruta apunta a un archivo que no es una KV de este motor, da error y no lo toca. Las KV de `llama` no sirven aquí.

## Fidelidad

Comparado con llama.cpp en la misma placa, con 696 tokens leídos por la CPU: coseno de los logits 0,9993 con su KV F16 y 0,9976 con su KV Q8_0, que redondea de otra forma. Con Q8_0, nuestro motor daba 0,9974 frente a esa misma referencia F16. Coincide todo lo escrito (10 y 16 tokens). En textos más largos la respuesta puede separarse de la de `llama` en algún punto: los dos motores redondean distinto.

## Límites

- Solo elección voraz, KV solo en INT8 y sin `--disk`.
- La NPU solo lee. Al escribir no compensa: con pocos tokens manda leer los pesos de la RAM.
- En procesadores sin SDOT funciona, pero con código escalar, muy lento: sirve para probar.

## Pruebas

```bash
speculative_test MODELO BORRADOR CARPETA [HILOS] [kernels|draft|cache]   # tests/gemma4/speculative.cpp
text_test MODELO REFERENCIA @texto.txt                                   # contra benchmarks/gemma4/text_ref.cpp con KV F16
reader_test MODELO [TOKENS] [MiB]                                         # lectura con NPU, bit a bit (tests/gemma4/reader.cpp)
read_bench MODELO TEXTO TOKENS [MiB] [COMPARAR] [REPETICIONES]            # velocidad y KL de la lectura
npu_attention_test                                                       # atención global, sin modelo (tests/gemma4/npu_attention.cpp)
typical MODELO TEXTOS... > src/gemma4/typical.hpp                         # tamaños típicos de K y V
text_bench MODELO CONTEXTO HILOS CABEZA LOTES                            # tiempo por lote y por fase
```

`kernels` no necesita modelo y se ejecuta al compilar. `draft` y `cache` pasan en la placa. En el PC solo se ha completado el caso corto de `draft`: el resto supera los 110 s con código escalar.
