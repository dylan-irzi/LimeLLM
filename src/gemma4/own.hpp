// Generación de texto con Gemma 4 E2B usando el motor propio (src/gemma4/text.hpp), sin llama.cpp.
#pragma once

#include "../policy.hpp"

namespace edge::gemma4 {

// Genera con --model y --prompt/--file/--question, con imágenes opcionales. Escribe el texto en stdout
// y una línea LIMELLM con las métricas en stderr.
void generate_text(const Options &o);

}  // namespace edge::gemma4
