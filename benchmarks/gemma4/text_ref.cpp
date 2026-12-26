// Referencia con llama.cpp para validar el texto propio de Gemma 4 (src/gemma4/text.hpp).
// Solo se compila donde están las fuentes fijadas de llama.cpp. Uso:
//   text_ref MODELO.gguf "TEXTO" SALIDA.bin [PASOS]
// Escribe: n tokens, sus ids, el tamaño del vocabulario, los logits del último token del prefill y
// los PASOS siguientes ids de la elección voraz.
#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {
int32_t argmax(const float *x, int32_t n) {
    int32_t best = 0;
    for (int32_t i = 1; i < n; ++i) if (x[i] > x[best]) best = i;
    return best;
}
}  // namespace

int main(int argc, char **argv) {
    if (argc < 4) { std::fprintf(stderr, "uso: text_ref MODELO TEXTO SALIDA [PASOS]\n"); return 2; }
    const int steps = argc > 4 ? std::atoi(argv[4]) : 16;

    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) { std::fprintf(stderr, "no carga el modelo\n"); return 1; }
    const llama_vocab *vocab = llama_model_get_vocab(model);
    const std::string text = argv[2];

    int n = llama_tokenize(vocab, text.data(), int32_t(text.size()), nullptr, 0, true, true);
    if (n >= 0) { std::fprintf(stderr, "tokenización\n"); return 1; }
    std::vector<llama_token> ids(size_t(-n));
    if (llama_tokenize(vocab, text.data(), int32_t(text.size()), ids.data(), int32_t(ids.size()), true, true) != int32_t(ids.size())) return 1;

    auto cp = llama_context_default_params();
    cp.n_ctx = uint32_t(ids.size() + steps + 64);
    cp.n_batch = cp.n_ubatch = 512;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (const char *kv = std::getenv("REF_KV")) if (std::string(kv) == "q8") {     // KV en Q8_0, como el motor
        cp.type_k = cp.type_v = GGML_TYPE_Q8_0;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    cp.embeddings = true;                       // además, el estado oculto tras la norma final
    llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    llama_batch_ext *batch = llama_batch_ext_init(ctx);
    const int32_t vocab_n = llama_vocab_n_tokens(vocab);

    // Prefill en bloques de 256 tokens; logits solo del último token.
    std::vector<float> logits(vocab_n);
    std::vector<float> hidden;                  // estado oculto del último token (antes de la matriz de salida)
    const int32_t n_embd = llama_model_n_embd(model);
    for (size_t a = 0; a < ids.size(); a += 256) {
        const size_t b = std::min(ids.size(), a + 256);
        llama_batch_ext_clear(batch);
        int last = 0;
        for (size_t i = a; i < b; ++i) {
            const int ix = llama_batch_ext_add_token(batch, 0, ids[i]);
            const llama_pos absolute = llama_pos(i);
            llama_batch_ext_set_pos(batch, ix, &absolute);
            last = ix;
        }
        if (b == ids.size()) llama_batch_ext_set_output_logits(batch, last, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) return 1;
        if (b == ids.size()) {
            std::memcpy(logits.data(), llama_get_logits_ith(ctx, last), sizeof(float) * vocab_n);
            const float *h = llama_get_embeddings_ith(ctx, last);
            hidden.assign(h, h + n_embd);
        }
    }
    const std::vector<float> prefill = logits;

    std::vector<int32_t> gen;
    llama_pos pos = llama_pos(ids.size());
    for (int s = 0; s < steps; ++s) {
        const int32_t id = argmax(logits.data(), vocab_n);
        gen.push_back(id);
        llama_batch_ext_clear(batch);
        const int ix = llama_batch_ext_add_token(batch, 0, id);
        llama_batch_ext_set_pos(batch, ix, &pos);
        ++pos;
        llama_batch_ext_set_output_logits(batch, ix, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) return 1;
        std::memcpy(logits.data(), llama_get_logits_ith(ctx, ix), sizeof(float) * vocab_n);
    }

    std::ofstream out(argv[3], std::ios::binary);
    const int32_t n_tok = int32_t(ids.size());
    out.write(reinterpret_cast<const char *>(&n_tok), 4);
    out.write(reinterpret_cast<const char *>(ids.data()), 4 * ids.size());
    out.write(reinterpret_cast<const char *>(&vocab_n), 4);
    out.write(reinterpret_cast<const char *>(prefill.data()), 4 * size_t(vocab_n));
    const int32_t n_gen = int32_t(gen.size());
    out.write(reinterpret_cast<const char *>(&n_gen), 4);
    out.write(reinterpret_cast<const char *>(gen.data()), 4 * gen.size());
    if (argc > 5) {                             // ruta del estado oculto
        std::ofstream h(argv[5], std::ios::binary);
        h.write(reinterpret_cast<const char *>(hidden.data()), 4 * hidden.size());
    }
    std::printf("tokens=%d vocab=%d generados=%d\n", n_tok, vocab_n, n_gen);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
