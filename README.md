# LimeLLM

Motor de inferencia local para **Gemma 4 E2B** en **Orange Pi 5 de 8 GB** (RK3588S, Linux ARM64). Ejecuta texto e imágenes sin nube, con código propio en C++17 y un backend de NPU propio en C++ y Rust.

No usa llama.cpp: el motor, el tokenizador y el lector GGUF son propios. ggml (MIT) va vendorizado en `vendor/ggml`.

El proyecto busca ejecutar motores de LLM en la Orange Pi 5: medir qué modelos caben en sus 8 GB, qué velocidad dan con la NPU del RK3588S y qué parte del trabajo conviene dejar a cada unidad.

## Modelos probados

| Modelo | Para qué | Archivos |
|---|---|---|
| Gemma 4 E2B-it (Q4_0) | Texto: lectura con NPU y CPU, escritura en los A76 | `gemma-4-E2B-it-Q4_0.gguf` |
| Gemma 4 E2B-it, borrador oficial | Acelera la escritura con el modelo grande | `gemma-4-E2B-it-assistant-q8_0.gguf` |
| Gemma 4 E2B-it, proyector de imagen | Preguntas sobre fotos | `mmproj-gemma-4-E2B-it-BF16.gguf` |
| SenseNova-Decision-4B (Q4_K_M) | Decisiones: probabilidades de opciones y cajas, sin texto | `SenseNova-Decision-4B-Q4_K_M.gguf` + `mmproj-SenseNova-Decision-4B-F16.gguf` |

## Qué hace

- **Texto:** lee textos largos con NPU y CPU a la vez, y genera la respuesta con los cores A76.
- **Borrador:** usa el modelo de borrador oficial de Google para acelerar la escritura.
- **Imágenes:** Gemma 4 con `mmproj` para preguntas sobre fotos.
- **Decisiones:** SenseNova-Decision-4B devuelve probabilidades para opciones o cajas de objetos, sin escribir texto.
- **Salida:** la CLI ejecuta un turno por proceso, envía el texto a stdout y las métricas en JSON a stderr.

## Uso rápido

```bash
bash tools/npu/deploy.sh    # desde el PC: compila en la placa
# en la placa
bin/limellm-npu-exp --model /documents/edgecore/models/gemma-4-E2B-it-Q4_0.gguf --prompt 'Tu pregunta'
```

Para desactivar cada parte: `--backend cpu` y `--draft off`. Si falta RAM para la NPU, el motor sigue en CPU.

## Cifras medidas

| Caso | Resultado |
|---|---|
| Texto largo (8192 tokens), hasta el primer token | 13,5 s, frente a 34,7 s con llama.cpp |
| Escritura con borrador, textos cortos | 15–28 tok/s con la placa fresca |
| SenseNova-Decision-4B, lectura | 160–170 tok/s, frente a 15 tok/s con llama.cpp en CPU |

Las medidas completas y sus límites están en [docs/npu](docs/npu/README.md).

## Documentación

- [NPU](docs/npu/README.md) · [Textos largos](docs/npu/long-context.md) · [Escritura y borrador](docs/npu/writing.md)
- [Texto con el motor propio](docs/npu/own-text.md) · [Cabeza rápida](docs/npu/fast-head.md) · [Expertos en SSD](docs/npu/experts.md)
- [Imágenes con Gemma 4](docs/npu/gemma-images.md) · [SenseNova-Decision](docs/npu/sensenova.md) · [Memoria](docs/npu/memory.md)

## Licencia

Código propio bajo la licencia de [LICENSE](LICENSE). Las dependencias de terceros están en [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
