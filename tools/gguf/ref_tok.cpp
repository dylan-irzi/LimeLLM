// Referencia: tokeniza con llama.cpp (llama_tokenize) para comparar con tok.cpp.
// Uso: ref_tok MODELO.gguf ARCHIVO [--special]
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>

#include "llama.h"

int main(int argc, char **argv) {
    if (argc < 3) { std::cerr << "uso: ref_tok MODELO.gguf ARCHIVO [--special]\n"; return 2; }
    const bool special = argc > 3 && std::string(argv[3]) == "--special";
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) { std::cerr << "no se pudo cargar\n"; return 1; }
    const llama_vocab *vocab = llama_model_get_vocab(model);
    std::ifstream in(argv[2], std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();
    std::vector<llama_token> tokens(text.size() + 16);
    int n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), tokens.data(), (int32_t) tokens.size(),
                           /*add_special=*/false, /*parse_special=*/special);
    if (n < 0) { std::cerr << "buffer insuficiente\n"; return 1; }
    for (int i = 0; i < n; ++i) std::printf(i ? " %d" : "%d", tokens[i]);
    std::printf("\n");
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
