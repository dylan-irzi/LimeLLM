// Prueba del texto propio de Gemma 4 contra la salida de benchmarks/gemma4/text_ref.cpp (llama.cpp).
//   text_test MODELO.gguf REFERENCIA.bin "TEXTO" [HILOS] [ESTADO_OCULTO.h]
// Comprueba: la tokenización, los logits del prefill (coseno y argmax) y la secuencia voraz.
#include "../../src/gemma4/draft.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

using namespace edge::gemma4;

namespace {

int failures = 0;

void check(bool ok, const std::string &what) {
    std::printf("%-58s %s\n", what.c_str(), ok ? "bien" : "FALLA");
    if (!ok) ++failures;
}

// Todas las mitades de 16 bits que no son NaN deben volver idénticas al pasar por float.
void half_round_trip() {
    bool ok = true;
    for (uint32_t h = 0; h < 65536; ++h) {
        const uint16_t x = uint16_t(h);
        const float f = half_to_float(x);
        if (std::isnan(f)) continue;
        if (float_to_half(f) != x && !(x == 0x8000 && float_to_half(f) == 0x8000)) { ok = false; break; }
    }
    check(ok, "conversión f16 ↔ float, todas las mitades");
    const float probe[] = {0.1f, -2.5f, 65504.f, 6e-8f, 1e-5f};
    bool rounding = true;
    for (float f : probe) {
        if (std::fabs(half_to_float(float_to_half(f)) - f) > std::fabs(f) * 1e-3f + 1e-7f) rounding = false;
    }
    check(rounding, "redondeo de float a f16 dentro de la precisión");
}

int32_t argmax(const std::vector<float> &x) { return int32_t(std::max_element(x.begin(), x.end()) - x.begin()); }

}  // namespace

int main(int argc, char **argv) {
    if (argc < 4) { std::fprintf(stderr, "uso: text_test MODELO REFERENCIA TEXTO [HILOS]\n"); return 2; }
    const std::string model = argv[1], ref_path = argv[2];
    std::string text = argv[3];
    if (!text.empty() && text[0] == '@') {          // @archivo: el texto va en un archivo, sin el último salto de línea
        std::ifstream f(text.substr(1), std::ios::binary);
        text.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        if (!text.empty() && text.back() == '\n') text.pop_back();
    }
    const int threads = argc > 4 ? std::atoi(argv[4]) : 4;

    half_round_trip();

    // Referencia: ids, logits del prefill y la elección voraz de llama.cpp.
    std::ifstream in(ref_path, std::ios::binary);
    if (!in) { std::fprintf(stderr, "no se pudo abrir %s\n", ref_path.c_str()); return 2; }
    int32_t n_tok = 0, vocab = 0, n_gen = 0;
    in.read(reinterpret_cast<char *>(&n_tok), 4);
    std::vector<int32_t> ref_ids(n_tok);
    in.read(reinterpret_cast<char *>(ref_ids.data()), 4 * size_t(n_tok));
    in.read(reinterpret_cast<char *>(&vocab), 4);
    std::vector<float> ref_logits(vocab);
    in.read(reinterpret_cast<char *>(ref_logits.data()), 4 * size_t(vocab));
    in.read(reinterpret_cast<char *>(&n_gen), 4);
    std::vector<int32_t> ref_gen(n_gen);
    in.read(reinterpret_cast<char *>(ref_gen.data()), 4 * size_t(n_gen));
    if (!in) { std::fprintf(stderr, "referencia incompleta\n"); return 2; }

    Text lm(model, threads, 2048);
    check(lm.vocab() == vocab, "vocabulario igual que llama.cpp");

    // Tokenización: BOS y texto con marcadores especiales reconocidos, como llama_tokenize(parse_special).
    std::vector<int32_t> ids{lm.tokenizer().bos()};
    const auto body = lm.tokenizer().encode(text, true);
    ids.insert(ids.end(), body.begin(), body.end());
    check(ids == ref_ids, "tokenización igual que llama.cpp");
    if (ids != ref_ids) {
        std::printf("  ids nuestros:");
        for (auto i : ids) std::printf(" %d", i);
        std::printf("\n  ids de llama:");
        for (auto i : ref_ids) std::printf(" %d", i);
        std::printf("\n");
    }

    // Prefill con todos los tokens de una vez.
    std::vector<Input> in_steps(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) in_steps[i].id = ids[i];
    const auto t0 = std::chrono::steady_clock::now();
    lm.eval(in_steps.data(), int(in_steps.size()), 1);
    std::vector<float> logits;
    const auto t1 = std::chrono::steady_clock::now();
    lm.logits(lm.hidden(0), logits);
    const std::vector<float> first_hidden(lm.hidden(0), lm.hidden(0) + lm.n_embd());
    std::printf("prefill: %zu tokens en %.2f s (%.1f tok/s)\n", ids.size(),
                std::chrono::duration<double>(t1 - t0).count(),
                double(ids.size()) / std::chrono::duration<double>(t1 - t0).count());
    double dot = 0, na = 0, nb = 0, worst = 0;
    for (int i = 0; i < vocab; ++i) {
        dot += double(logits[i]) * ref_logits[i];
        na += double(logits[i]) * logits[i];
        nb += double(ref_logits[i]) * ref_logits[i];
        worst = std::max(worst, std::fabs(double(logits[i]) - ref_logits[i]));
    }
    const double cosine = dot / std::sqrt(na * nb);
    std::printf("prefill: coseno %.6f, diferencia máxima %.4f\n", cosine, worst);
    check(cosine > 0.999, "logits del prefill: coseno > 0,999");
    check(argmax(logits) == argmax(std::vector<float>(ref_logits)), "logits del prefill: mismo token elegido");
    if (argc > 5) {                                  // estado oculto de llama.cpp, para separar capas y matriz de salida
        std::ifstream hf(argv[5], std::ios::binary);
        std::vector<float> ref_h(lm.n_embd());
        hf.read(reinterpret_cast<char *>(ref_h.data()), 4 * ref_h.size());
        const auto &mine = first_hidden;
        double hd = 0, ha = 0, hb = 0, hw = 0;
        for (size_t i = 0; i < ref_h.size(); ++i) {
            hd += double(mine[i]) * ref_h[i];
            ha += double(mine[i]) * mine[i];
            hb += double(ref_h[i]) * ref_h[i];
            hw = std::max(hw, std::fabs(double(mine[i]) - ref_h[i]));
        }
        std::printf("estado oculto: coseno %.6f, diferencia máxima %.4f\n", hd / std::sqrt(ha * hb), hw);
    }

    // Elección voraz, un paso cada vez, como en el bucle de generación.
    int32_t first_bad = -1;
    std::string out;
    std::vector<float> cur = logits;
    // Solo se compara hasta el primer fin de turno de la referencia: después llama sigue escribiendo.
    int32_t limit = n_gen;
    for (int32_t s = 0; s < n_gen; ++s) if (ref_gen[s] == 1 || ref_gen[s] == 106) { limit = s + 1; break; }
    for (int32_t s = 0; s < n_gen; ++s) {
        const int32_t id = argmax(cur);
        out += lm.piece(id);
        if (s < limit && id != ref_gen[s] && first_bad < 0) {
            first_bad = s;
            float second = -INFINITY;
            for (int i = 0; i < vocab; ++i) if (i != id) second = std::max(second, cur[i]);
            std::printf("  paso %d: nuestro %d (%.4f) frente a llama %d; segundo mejor %.4f\n",
                        s, id, cur[id], ref_gen[s], second);
        }
        const Input one{id, nullptr};
        lm.eval(&one, 1, 1);
        lm.logits(lm.hidden(0), cur);
    }
    const auto t2 = std::chrono::steady_clock::now();
    std::printf("generación: %d tokens en %.2f s\n", n_gen, std::chrono::duration<double>(t2 - t1).count() );
    check(first_bad < 0, "escritura voraz igual que llama.cpp (" + std::to_string(limit) + " tokens hasta el fin de turno)");
    std::printf("texto: %s\n", out.c_str());
    for (int32_t s = 0; s < std::min<int32_t>(n_gen, 4); ++s) {
        std::printf("  id %d -> [%s] tipo %d\n", ref_gen[s], lm.piece(ref_gen[s]).c_str(), lm.tokenizer().type(ref_gen[s]));
    }

    std::printf(failures ? "RESULTADO: FALLAN %d comprobaciones\n" : "RESULTADO: todo bien\n", failures);
    return failures ? 1 : 0;
}
