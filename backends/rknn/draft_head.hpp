// Cabeza por grupos del borrador de Gemma 4 E2B. El vocabulario está repartido en
// 2048 grupos de 128 tokens. Se puntúan los centroides y solo se evalúan los tokens
// de los 32 mejores grupos, como en la implementación de referencia (use_ordered_embeddings).
// llama.cpp evalúa los 262144: es la mayor parte del coste de cada propuesta.
#pragma once
#include "attention.hpp"
#include <algorithm>
#include <numeric>

namespace edge {
struct DraftHead {
    int width = 0, clusters = 0, top = 32, tokens = 0;
    std::vector<float> centroids;       // [clusters][width]
    std::vector<int32_t> order;         // [clusters][tokens / clusters]
    std::vector<int> best;              // trabajo compartido entre hilos
    std::vector<int8_t> q;
    std::vector<float> d;

    // Hilo 0: elige grupos y cuantiza el estado.
    void choose(const float *x) {
        std::vector<float> score(clusters);
        for (int c = 0; c < clusters; ++c) {
            const float *w = &centroids[size_t(c) * width];
            float part[16] = {};
            for (int i = 0; i < width; i += 16) for (int k = 0; k < 16; ++k) part[k] += w[i + k] * x[i + k];
            score[c] = std::accumulate(part, part + 16, 0.f);
        }
        best.resize(clusters);
        std::iota(best.begin(), best.end(), 0);
        std::nth_element(best.begin(), best.begin() + top - 1, best.end(), [&](int a, int b) { return score[a] > score[b]; });
        q.resize(width);
        d.resize(width / 32);
        for (int b = 0; b < width / 32; ++b) {
            d[b] = npu::peak(x + b * 32, 32) / 127;
            for (int e = 0; e < 32; ++e) q[b * 32 + e] = d[b] ? int8_t(std::nearbyint(x[b * 32 + e] / d[b])) : 0;
        }
    }
    // Grupos [from, to) de los elegidos. rows: matriz Q8_0 del vocabulario.
    void score(const uint8_t *rows, size_t stride, int from, int to, float *out) const {
        const int each = tokens / clusters;
        for (int g = from; g < to; ++g) {
            const int32_t *ids = &order[size_t(best[g]) * each];
            for (int i = 0; i < each; ++i) {
                if (i + 8 < each) __builtin_prefetch(rows + ids[i + 8] * stride);
                const auto *r = reinterpret_cast<const npu::Q8Block *>(rows + ids[i] * stride);
                float s = 0;
                for (int b = 0; b < width / 32; ++b) {
                    int32_t z = 0;
                    for (int e = 0; e < 32; ++e) z += int(r[b].q[e]) * q[b * 32 + e];
                    s += z * d[b] * npu::half_to_float(r[b].d);
                }
                out[ids[i]] = s;
            }
        }
    }
};
} // namespace edge
