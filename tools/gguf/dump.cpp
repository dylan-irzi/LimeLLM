// Vuelca metadatos y tensores de un GGUF con el lector propio (src/gguf/gguf.hpp).
// Uso: dump ARCHIVO.gguf
#include <cstdio>
#include <iostream>

#include "../../src/gguf/gguf.hpp"

using namespace edge::gguf;

static std::string show(const Value &v) {
    switch (v.type) {
        case 8: return "\"" + v.s.substr(0, 60) + (v.s.size() > 60 ? "..." : "") + "\"";
        case 6: case 12: return std::to_string(v.f);
        case 9: return "[" + std::to_string(v.items.size()) + " elementos]";
        default: return std::to_string(v.i);
    }
}

int main(int argc, char **argv) {
    if (argc != 2) { std::cerr << "uso: dump ARCHIVO.gguf\n"; return 2; }
    try {
        File f(argv[1]);
        std::printf("version %u, alineación %llu, %zu claves, %zu tensores\n", f.version(),
                    static_cast<unsigned long long>(f.alignment()), f.kv().size(), f.tensors().size());
        for (const auto &[k, v] : f.kv()) std::printf("KV %s = %s\n", k.c_str(), show(v).c_str());
        uint64_t total = 0;
        for (const auto &t : f.tensors()) {
            total += t.bytes;
            std::printf("T %s %s [", t.name.c_str(), type_info(t.type).name);
            for (size_t d = 0; d < t.dims.size(); ++d) std::printf("%s%llu", d ? "x" : "", static_cast<unsigned long long>(t.dims[d]));
            std::printf("] %llu\n", static_cast<unsigned long long>(t.bytes));
        }
        std::printf("TOTAL_BYTES %llu\n", static_cast<unsigned long long>(total));
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
