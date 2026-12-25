#pragma once
#include "policy.hpp"
#include <cstdint>
#include <vector>

namespace edge {
// Imágenes de una petición a Gemma 4: se abren al construirla y read() las convierte en tokens.
class Pictures {
public:
    static constexpr int kWidth = 1536;     // valores por token: los de Gemma 4 E2B
    struct One {
        int tokens;
        uint64_t mark;                      // identifica su contenido y el archivo que la lee
        int width, height;
        std::vector<uint8_t> rgb;
    };
    explicit Pictures(const Options &o);
    // available: RAM que se puede usar, o 0 si no se sabe.
    void read(uint64_t available);
    const float *row(int i) const { return &rows[size_t(i) * kWidth]; }     // todas las imágenes seguidas
    std::vector<One> list;
    int tokens = 0;
    double open_ms = 0, load_ms = 0, read_ms = 0;
    uint64_t npu_jobs = 0, npu_failed = 0;

private:
    const Options &o;
    std::string encoder;
    std::vector<float> rows;
};
} // namespace edge
