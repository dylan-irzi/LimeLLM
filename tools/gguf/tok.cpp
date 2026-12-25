// Tokeniza el contenido de un archivo con el tokenizador propio y escribe los ids separados por espacios.
// Uso: tok MODELO.gguf ARCHIVO [--special]
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>

#include "../../src/gguf/gguf.hpp"
#include "../../src/tokenizer/gemma4.hpp"

int main(int argc, char **argv) {
    if (argc < 3) { std::cerr << "uso: tok MODELO.gguf ARCHIVO [--special]\n"; return 2; }
    const bool special = argc > 3 && std::string(argv[3]) == "--special";
    try {
        edge::gguf::File f(argv[1]);
        edge::tok::Gemma4 t(f);
        std::ifstream in(argv[2], std::ios::binary);
        std::stringstream ss;
        ss << in.rdbuf();
        const auto ids = t.encode(ss.str(), special);
        for (size_t i = 0; i < ids.size(); ++i) std::printf(i ? " %d" : "%d", ids[i]);
        std::printf("\n");
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
