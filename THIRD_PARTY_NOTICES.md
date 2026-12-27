# Avisos de terceros

Este proyecto incluye o usa el código de terceros que se lista aquí. Cada uno conserva su licencia original.

## Vendorizado en el repositorio

| Componente | Ruta | Licencia | Notas |
| --- | --- | --- | --- |
| ggml | `vendor/ggml/` | MIT (`vendor/ggml/LICENSE`, "The ggml authors") | Biblioteca de tensores y lector GGUF, copiada de llama.cpp en la revisión `a1798caa4710c4e0a59bdad63f2e8aae69e1b65f`. Solo se incluye el backend de CPU; se han quitado los demás backends. |
| wuffs | `vendor/wuffs/` | MIT o Apache-2.0 (ver `vendor/wuffs/LICENSE`) | Decodificador de PNG y JPEG. Copia de la revisión que usaba llama.cpp: `wuffs-v0.4.c`, `wuffs-config.h`, `wuffs-image.c/.h`, `wuffs-v0.4-impl.c`. |
| nlohmann/json 3.12.0 | `vendor/nlohmann/` | MIT (ver `vendor/nlohmann/LICENSE`) | Biblioteca JSON de una sola cabecera, con el parche de anidamiento profundo que aplica llama.cpp. |
| Tablas Unicode del pretokenizador qwen35 | `src/qwen35/unicode_flags.hpp` | MIT (llama.cpp, `src/unicode-data.cpp`) y los ficheros UCD de Unicode | Categorías y espacios en blanco por rango. Generadas con `tools/qwen35/gen_unicode_flags.py`. Sirven para que el tokenizador de SenseNova dé los mismos ids que llama.cpp. |

## Pesos de modelos

Los pesos de Gemma 4 y de SenseNova-Decision no están en este repositorio, y tienen sus propias condiciones de uso. `tools/fetch-model.sh` descarga el GGUF de Gemma 4 E2B desde su origen. El GGUF de SenseNova-Decision-4B (`sensenova/SenseNova-Decision-4B-GGUF-Q4`) se declara bajo Apache-2.0 en su repositorio.
