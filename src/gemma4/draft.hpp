// Borrador oficial de Gemma 4 E2B (4 capas, 256 de ancho) con cálculo propio.
// No tiene KV: lee la del modelo grande. Recibe el último token y el estado final del modelo grande,
// y propone los siguientes. El modelo grande los comprueba todos en un lote, así que el texto es el
// mismo que escribiría solo; únicamente cambia el tiempo.
#pragma once
#include "text.hpp"
#include <numeric>

namespace edge::gemma4 {
class Draft {
public:
    Draft(const std::string &path, Text &target) : target(target), weights(path), layers(target.pool) {
        const std::string arch = "gemma4-assistant";
        if (weights.need("general.architecture").s != arch || weights.integer(arch + ".embedding_length_out") != target.n_embd() ||
            weights.integer(arch + ".vocab_size") != target.vocab())
            throw std::runtime_error("El borrador no corresponde a Gemma 4 E2B");
        layers.load(weights, arch, 0);
        for (auto &y : layers.list) {
            y.read = &target.shared_kv(y.local);
            if (y.read->dim != y.dim) throw std::runtime_error("El borrador no puede leer la KV del modelo");
        }
        const int64_t E = layers.E, W = target.n_embd();
        before = weights.matrix("nextn.pre_projection.weight", 2 * W, E);
        after = weights.matrix("nextn.post_projection.weight", E, W);
        words = weights.matrix("token_embd.weight", E, target.vocab());
        norm = weights.vector("output_norm.weight", E);
        if (words.type != Wt::Q8_0) throw std::runtime_error("El vocabulario del borrador debe ser Q8_0");
        layers.pack_all();
        pack(before, target.pool);
        pack(after, target.pool);

        // Cabeza por grupos: 2048 centroides y los 128 tokens de cada uno (tools/npu/convert_draft.py).
        const auto &c = weights.need("edgecore.draft.centroids").items, &o = weights.need("edgecore.draft.order").items;
        groups = int(c.size() / size_t(E));
        each = groups ? int(o.size() / size_t(groups)) : 0;
        if (groups < kGroups || c.size() != size_t(groups) * E || o.size() != size_t(target.vocab()) || o.size() != size_t(groups) * each)
            throw std::runtime_error("Grupos del borrador inválidos");
        for (const auto &x : c) centroids.push_back(float(x.f));
        for (const auto &x : o) {
            if (x.i < 0 || x.i >= target.vocab()) throw std::runtime_error("Grupos del borrador inválidos");
            order.push_back(int32_t(x.i));
        }
        // Las filas de cada grupo, juntas: se leen seguidas en lugar de saltar por el vocabulario.
        rows = buffer<uint8_t>(size_t(target.vocab()) * words.row_bytes);
        target.pool.split(groups, 16, [&](int64_t a, int64_t b) {
            for (int64_t i = a * each; i < b * each; ++i) std::memcpy(&rows[size_t(i) * words.row_bytes], words.raw + size_t(order[i]) * words.row_bytes, words.row_bytes);
        });
        Weights::release(words);
        state.resize(W);
    }

    struct Guess { int32_t id; float p; };      // p: probabilidad que le da el borrador entre los tokens evaluados

    // Estado del modelo grande tras el último token confirmado.
    void observe(const float *hidden) { std::copy(hidden, hidden + state.size(), state.begin()); }

    // Token siguiente a id, que ocupa la posición pos y aún no está en la KV. Llamadas seguidas
    // encadenan propuestas; todas usan la misma pos, como en la implementación de referencia.
    Guess next(int32_t id, int64_t pos) {
        const int64_t E = layers.E, W = target.n_embd();
        Pool &pool = target.pool;
        input.resize(2 * W);
        target.embed(id, input.data());
        std::copy(state.begin(), state.end(), input.begin() + W);
        x.resize(1, 2 * W);
        x.set(0, input.data());
        layers.X.resize(E);
        matmul({{&before, layers.X.data()}}, x, 1, pool);
        layers.place(1, pos);
        for (size_t l = 0; l < layers.list.size(); ++l) layers.run(l, 1, pos, 0, 0, nullptr, 0);
        float *h = layers.X.data();
        qwen35::rms_norm(h, norm, h, int(E), layers.eps);
        x.resize(1, E);
        x.set(0, h);
        matmul({{&after, state.data()}}, x, 1, pool);
        return pick(h);
    }

private:
    static constexpr int kGroups = 32;          // grupos que se evalúan, como use_ordered_embeddings
    Text &target;
    Weights weights;
    Layers layers;
    Mat before, after, words;
    const float *norm{};
    int groups = 0, each = 0;
    std::vector<float> centroids, state, input, near, scores;
    std::vector<int32_t> order, best;
    Buffer<uint8_t> rows;                       // [grupo][token] filas Q8_0
    Q8Rows x;

    Guess pick(const float *h) {
        const int E = int(layers.E);
        near.resize(groups);
        best.resize(groups);
        for (int g = 0; g < groups; ++g) near[g] = qwen35::dot(&centroids[size_t(g) * E], h, E);
        std::iota(best.begin(), best.end(), 0);
        std::nth_element(best.begin(), best.begin() + kGroups - 1, best.end(), [&](int a, int b) { return near[a] > near[b]; });
        scores.resize(size_t(kGroups) * each);
        target.pool.split(kGroups, 4, [&](int64_t a, int64_t b) {
            for (int64_t i = a * each; i < b * each; ++i) scores[i] = score(&rows[(size_t(best[i / each]) * each + i % each) * words.row_bytes], x.row(0), x.scale(0), E / 32);
        });
        const int at = int(std::max_element(scores.begin(), scores.end()) - scores.begin());
        const float top = scores[at];
        if (!std::isfinite(top)) throw std::runtime_error("Logits inválidos en el borrador");
        float sum = 0;
        for (float s : scores) if (s > top - 16) sum += std::exp(s - top);
        return {order[size_t(best[at / each]) * each + at % each], 1 / sum};
    }
    static float score(const uint8_t *w, const int8_t *q, const float *d, int blocks) {
        float s = 0;
        for (int b = 0; b < blocks; ++b, w += 34, q += 32) {
            uint16_t h;
            std::memcpy(&h, w, 2);
#ifdef EDGE_GEMMA_SDOT
            const auto *v = reinterpret_cast<const int8_t *>(w + 2);
            const int32_t z = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(v), vld1q_s8(q)), vld1q_s8(v + 16), vld1q_s8(q + 16)));
#else
            int32_t z = 0;
            for (int i = 0; i < 32; ++i) z += int32_t(int8_t(w[2 + i])) * q[i];
#endif
            s += float(z) * half_to_float(h) * d[b];
        }
        return s;
    }
};
} // namespace edge::gemma4
