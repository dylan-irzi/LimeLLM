#pragma once
// Petición de texto de Gemma 4 en tokens. La comparten los dos motores: leen exactamente lo mismo.
#include "picture.hpp"
#include "policy.hpp"
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace edge {
using Tokens = std::vector<int32_t>;

inline void append(Tokens &a, const Tokens &b) { a.insert(a.end(), b.begin(), b.end()); }

// Una sola petición de texto. Separar delimitadores y contenido impide interpretar
// marcadores escritos por el usuario como instrucciones de control del chat.
// doc: tokens iniciales que no dependen de la pregunta.
// Las filas de las imágenes van en su sitio con los identificadores -2, -3...
template <class Encode>
Tokens prepare(Encode &&encode, int32_t bos, const Options &o, const Pictures *pictures, int &needle_pos, int &doc) {
    if (bos < 0 || encode("<|turn>", true).size() != 1 ||
        encode("<turn|>", true).size() != 1)
        throw std::runtime_error("Faltan marcadores de Gemma 4");
    Tokens out{bos};
    std::string lead;
    if (!pictures) append(out, encode("<|turn>user\n", true));
    else {
        // Como la plantilla del modelo: cada imagen entre dos saltos de línea, y después el texto.
        if (encode("<|image>", true).size() != 1 || encode("<image|>", true).size() != 1) throw std::runtime_error("El GGUF no tiene los marcadores de imagen de Gemma 4");
        std::string before = "<|turn>user\n\n\n<|image>";
        int row = 0;
        for (const auto &p : pictures->list) {
            append(out, encode(before, true));
            for (int i = 0; i < p.tokens; ++i) out.push_back(-2 - row++);
            before = "<image|>\n\n\n\n<|image>";
        }
        append(out, encode("<image|>", true));
        lead = "\n\n";
    }
    auto tail = encode("<turn|>\n<|turn>model\n", true);
    if (o.depth < 0) {
        if (!o.prompt.empty()) { append(out, encode(lead + o.prompt, false)); lead = "\n"; }
        else if (lead.empty()) lead = "\n";
        doc = int(out.size());
        if (!o.question.empty()) append(out, encode(lead + o.question, false));
    } else {
        append(out, encode("Lee el registro y localiza la clave de Faro.\n", false));
        const auto record = encode("\nLa clave de Faro es " + o.needle + ".\n", false);
        const auto query = encode("\n" + (o.question.empty() ? std::string("¿Cuál es la clave de Faro? Responde solo con sus seis dígitos.") : o.question), false);
        // Con --kv-cache el documento no puede depender de la longitud de la pregunta.
        const int asked = o.cache.empty() ? int(query.size()) : 64;
        const int room = o.ctx - o.limit - asked - int(out.size()+tail.size()+record.size());
        if (room < 0) throw std::runtime_error("Espacio insuficiente para la prueba");
        Tokens filler;
        for (int i = 0; int(filler.size()) < room; ++i) {
            append(filler, encode("Registro " + std::to_string(i) +
                ". La clave de Puerto es " + std::to_string(100000 + i) + ".\n", false));
        }
        const int split = room * o.depth / 100;
        out.insert(out.end(), filler.begin(), filler.begin()+split);
        needle_pos = int(out.size());
        append(out, record);
        out.insert(out.end(), filler.begin()+split, filler.begin()+room);
        doc = int(out.size());
        append(out, query);
    }
    append(out, tail);
    check_length(out.size(), o.limit, o.ctx);
    return out;
}
} // namespace edge
