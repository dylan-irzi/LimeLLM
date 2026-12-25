#pragma once
#include "llama.h"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
#include <sys/mman.h>

// Piezas comunes a la generación (engine.cpp) y a las decisiones (decision.cpp).
namespace edge {
using Clock = std::chrono::steady_clock;
inline double ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end-start).count();
}

// Tras la carga los pesos viven en la copia reempaquetada (CPU_REPACK), así que las
// páginas del mapeo del GGUF solo duplicaban RAM. Son de solo lectura: si algo las
// necesita, el núcleo las vuelve a leer del archivo.
inline void release_mapped_file(const std::string &path) {
    std::ifstream maps("/proc/self/maps");
    std::string line;
    while (std::getline(maps, line)) {
        const auto tail = line.size() > path.size() ? line.size() - path.size() : 0;
        if (tail == 0 || line[tail-1] != ' ' || line.compare(tail, path.size(), path) != 0) continue;
        unsigned long start = 0, end = 0;
        if (std::sscanf(line.c_str(), "%lx-%lx", &start, &end) == 2)
            madvise(reinterpret_cast<void *>(start), end - start, MADV_DONTNEED);
    }
}

struct Backend {
    Backend() {
        llama_log_set([](ggml_log_level level, const char *text, void *) {
            if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR)
                std::fputs(text, stderr);
        }, nullptr);
        llama_backend_init();
    }
    ~Backend() { llama_backend_free(); }
};

inline std::string meta(const llama_model *m, const char *key) {
    char buf[80]{};
    llama_model_meta_val_str(m, key, buf, sizeof buf);
    return buf;
}
} // namespace edge
