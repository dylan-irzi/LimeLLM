// Capas de Gemma 4: las comparten el modelo grande (text.hpp) y su borrador (draft.hpp).
// Cada capa: RMS + atención + post-norma, FFN GELU en paralelo + post-norma y, en el modelo grande,
// la puerta con el embedding propio de la capa (PLE). Mismo grafo que llama.cpp (gemma4.cpp).
#pragma once
#include "memory.hpp"
#include "../gguf/gguf.hpp"
#include "../qwen35/kernels.hpp"

#ifdef EDGE_GEMMA_PROFILE
#include <chrono>
#endif

namespace edge::gemma4 {
struct Layer {
    bool local = false;                 // ventana de 512 en lugar de todo el contexto
    int dim = 0, ff = 0;                // por cabeza y ancho de la FFN
    Mat q, k, v, o, gate, up, down, ple_gate, ple_out;
    const float *attn_norm{}, *q_norm{}, *k_norm{}, *post_attn{}, *ffn_norm{}, *post_ffn{}, *ple_norm{};
    float scale = 1;
    Kv *write{};                        // KV propia, o nulo si reutiliza la de otra capa
    const Kv *read{};
};

// Lectura de un GGUF con los nombres y formas comprobados.
class Weights {
public:
    explicit Weights(const std::string &path) : file(path) {}
    const gguf::Value *find(const std::string &key) const { return file.find(key); }
    int64_t integer(const std::string &key) const { return need(key).i; }
    double real(const std::string &key, double fallback) const { const auto *v = find(key); return v ? v->f : fallback; }
    const gguf::Value &need(const std::string &key) const {
        const auto *v = find(key);
        if (!v) throw std::runtime_error("Al GGUF le falta la clave " + key);
        return *v;
    }
    bool has(const std::string &name) const { return file.tensor(name) != nullptr; }
    const float *vector(const std::string &name, int64_t n) const {
        const auto &t = tensor(name);
        if (t.type != uint32_t(Wt::F32) || t.dims.size() != 1 || int64_t(t.dims[0]) != n) throw std::runtime_error("Forma inesperada en " + name);
        return reinterpret_cast<const float *>(t.data);
    }
    Mat matrix(const std::string &name, int64_t K, int64_t N) const {
        const auto &t = tensor(name);
        if (t.dims.size() != 2 || int64_t(t.dims[0]) != K || int64_t(t.dims[1]) != N) throw std::runtime_error("Forma inesperada en " + name);
        return make_mat(t.data, t.type, K, N);
    }
    const gguf::Tensor &tensor(const std::string &name) const {
        const auto *t = file.tensor(name);
        if (!t) throw std::runtime_error("Al GGUF le falta el tensor " + name);
        return *t;
    }
    // Identifica el modelo por el principio de cada tensor y su tamaño.
    uint64_t mark() const {
        uint64_t h = 1469598103934665603ull;
        for (const auto &t : file.tensors()) {
            for (size_t i = 0; i < std::min<size_t>(64, t.bytes); ++i) h = (h ^ t.data[i]) * 1099511628211ull;
            h = (h ^ t.bytes) * 1099511628211ull;
        }
        return h;
    }
    // La copia agrupada sustituye a estas páginas del archivo: no hace falta tenerlas también en RAM.
    static void release(const Mat &m) {
        const auto a = (reinterpret_cast<uintptr_t>(m.raw) + 4095) / 4096 * 4096;
        const auto b = (reinterpret_cast<uintptr_t>(m.raw) + size_t(m.N) * m.row_bytes) / 4096 * 4096;
        if (a < b) madvise(reinterpret_cast<void *>(a), b - a, MADV_DONTNEED);
    }
    gguf::File file;
};

class Layers {
public:
    int64_t E = 0, P = 0;               // ancho del modelo y del PLE (0 si no tiene)
    int heads = 0;
    float eps = 1e-6f;
    std::vector<Layer> list;
    std::vector<float> X;               // [token][E], entrada y salida de cada capa
    Pool &pool;

    explicit Layers(Pool &pool) : pool(pool), attention(pool) {}

    // arch: prefijo de los metadatos. factors: divisores de las frecuencias de las capas globales.
    void load(const Weights &w, const std::string &arch, int64_t ple) {
        const auto key = [&](const char *k) { return w.integer(arch + "." + k); };
        E = key("embedding_length");
        P = ple;
        heads = int(key("attention.head_count"));
        eps = float(w.real(arch + ".attention.layer_norm_rms_epsilon", 1e-6));
        if (key("attention.head_count_kv") != 1 || key("attention.sliding_window") != kWindow) throw std::runtime_error("Atención de Gemma 4 no compatible");
        const auto &pattern = w.need(arch + ".attention.sliding_window_pattern"), &ff = w.need(arch + ".feed_forward_length");
        const auto n = size_t(key("block_count"));
        if (pattern.items.size() != n || (ff.type == 9 && ff.items.size() != n)) throw std::runtime_error("Metadatos de capas incompletos");
        for (int local = 0; local < 2; ++local) {
            const std::string s = local ? "_swa" : "";
            const int64_t dim = w.integer(arch + ".attention.key_length" + s);
            if (dim % 32 || dim > 512 || w.integer(arch + ".attention.value_length" + s) != dim || w.integer(arch + ".rope.dimension_count" + s) != dim)
                throw std::runtime_error("Dimensiones de atención no compatibles");
            const double base = w.real(arch + ".rope.freq_base" + s, local ? 1e4 : 1e6);
            const float *factors = !local && w.has("rope_freqs.weight") ? w.vector("rope_freqs.weight", dim / 2) : nullptr;
            for (int64_t i = 0; i < dim / 2; ++i) turns[local].speed.push_back(float(std::pow(base, -2.0 * double(i) / double(dim)) / (factors ? factors[i] : 1.f)));
        }
        list.resize(n);
        for (size_t l = 0; l < n; ++l) {
            Layer &y = list[l];
            const std::string b = "blk." + std::to_string(l) + ".";
            y.local = pattern.items[l].i != 0;
            y.dim = int(turns[y.local].speed.size()) * 2;
            y.ff = int(ff.type == 9 ? ff.items[l].i : ff.i);
            const int64_t all = int64_t(heads) * y.dim;
            y.q = w.matrix(b + "attn_q.weight", E, all);
            y.o = w.matrix(b + "attn_output.weight", all, E);
            y.gate = w.matrix(b + "ffn_gate.weight", E, y.ff);
            y.up = w.matrix(b + "ffn_up.weight", E, y.ff);
            y.down = w.matrix(b + "ffn_down.weight", y.ff, E);
            y.q_norm = w.vector(b + "attn_q_norm.weight", y.dim);
            y.attn_norm = w.vector(b + "attn_norm.weight", E);
            y.post_attn = w.vector(b + "post_attention_norm.weight", E);
            y.ffn_norm = w.vector(b + "ffn_norm.weight", E);
            y.post_ffn = w.vector(b + "post_ffw_norm.weight", E);
            if (w.has(b + "layer_output_scale.weight")) y.scale = *w.vector(b + "layer_output_scale.weight", 1);
            if (P) {
                y.ple_gate = w.matrix(b + "inp_gate.weight", E, P);
                y.ple_out = w.matrix(b + "proj.weight", P, E);
                y.ple_norm = w.vector(b + "post_norm.weight", E);
            }
        }
    }
    // KV propia de una capa del modelo grande.
    void add_kv(const Weights &w, size_t l, Kv &kv) {
        Layer &y = list[l];
        const std::string b = "blk." + std::to_string(l) + ".";
        y.k = w.matrix(b + "attn_k.weight", E, y.dim);
        y.v = w.matrix(b + "attn_v.weight", E, y.dim);
        y.k_norm = w.vector(b + "attn_k_norm.weight", y.dim);
        y.read = y.write = &kv;
    }
    void pack_all() {
        for (auto &y : list) for (Mat *m : {&y.q, &y.k, &y.v, &y.o, &y.gate, &y.up, &y.down, &y.ple_gate, &y.ple_out}) if (m->raw) {
            pack(*m, pool);
            Weights::release(*m);
        }
    }

    template <class F> void rows(int M, F &&fn) {
        if (M < 4) for (int t = 0; t < M; ++t) fn(t);
        else pool.split(M, 1, [&](int64_t a, int64_t b) { for (int64_t t = a; t < b; ++t) fn(t); });
    }
    // Giros de RoPE de M tokens desde p0. step 0: todos en la misma posición.
    void place(int M, int64_t p0) {
        for (auto &r : turns) { r.cs.resize(size_t(M) * r.speed.size()); r.sn.resize(size_t(M) * r.speed.size()); }
        rows(M, [&](int64_t t) {
            for (auto &r : turns) for (size_t i = 0, n = r.speed.size(); i < n; ++i) {
                const float a = float(p0 + t) * r.speed[i];
                r.cs[size_t(t) * n + i] = std::cos(a);
                r.sn[size_t(t) * n + i] = std::sin(a);
            }
        });
    }
    // Giro que place() preparó para su fila t.
    const float *cosines(bool local, int t) const { return &turns[local].cs[size_t(t) * turns[local].speed.size()]; }
    const float *sines(bool local, int t) const { return &turns[local].sn[size_t(t) * turns[local].speed.size()]; }
    // Capa l sobre las M filas de X. skip: filas que place() preparó antes de la primera de X.
    // ple: vector de esta capa para el token 0, y los de los siguientes cada ple_step valores.
    void run(size_t l, int M, int64_t p0, int skip, int extra, const float *ple, size_t ple_step) {
        using namespace qwen35;
        Layer &y = list[l];
        const int dim = y.dim, all = heads * dim, half = dim / 2;
        const auto &turn = turns[y.local];
        H.resize(size_t(M) * std::max<int64_t>(E, all));
        Q.resize(size_t(M) * all);
        A.resize(size_t(M) * all);
        D.resize(size_t(M) * E);
        G.resize(size_t(M) * y.ff);
        U.resize(size_t(M) * y.ff);

        lap(-1);
        in.resize(M, E);
        rows(M, [&](int64_t t) { rms_norm(&X[t * E], y.attn_norm, &H[t * E], int(E), eps); in.set(t, &H[t * E]); });
        if (y.write) {
            K.resize(size_t(M) * dim);
            V.resize(size_t(M) * dim);
            matmul({{&y.q, Q.data()}, {&y.k, K.data()}, {&y.v, V.data()}}, in, M, pool);
        } else matmul({{&y.q, Q.data()}}, in, M, pool);
        lap(0);
        rows(M, [&](int64_t t) {
            const float *cs = &turn.cs[size_t(t + skip) * half], *sn = &turn.sn[size_t(t + skip) * half];
            for (int h = 0; h < heads; ++h) {
                float *q = &Q[size_t(t) * all + h * dim];
                rms_norm(q, y.q_norm, q, dim, eps);
                rotate(q, cs, sn, half);
            }
            if (!y.write) return;
            float *k = &K[t * dim], *v = &V[t * dim];
            rms_norm(k, y.k_norm, k, dim, eps);
            rotate(k, cs, sn, half);
            rms_norm(v, nullptr, v, dim, eps);
            y.write->set(p0 + t, k, v);
        });
        lap(1);
        attention.run(*y.read, Q.data(), M, heads, p0, extra, A.data());

        lap(2);
        in.resize(M, all);
        rows(M, [&](int64_t t) { in.set(t, &A[t * all]); });
        matmul({{&y.o, D.data()}}, in, M, pool);
        rows(M, [&](int64_t t) {
            rms_norm(&D[t * E], y.post_attn, &D[t * E], int(E), eps);
            add(&X[t * E], &D[t * E], int(E));
            rms_norm(&X[t * E], y.ffn_norm, &H[t * E], int(E), eps);
        });
        lap(3);
        in.resize(M, E);
        rows(M, [&](int64_t t) { in.set(t, &H[t * E]); });
        matmul({{&y.gate, G.data()}, {&y.up, U.data()}}, in, M, pool);
        lap(4);
        in.resize(M, y.ff);
        constexpr int part = 1024;
        pool.split(int64_t(M) * y.ff / part, 1, [&](int64_t a, int64_t b) {
            for (int64_t i = a * part; i < b * part; i += part) {
                gelu(&G[i], part);
                for (int j = 0; j < part; ++j) G[i + j] *= U[i + j];
                quantize_q8(&G[i], part, &in.q[i], &in.d[i / 32]);
            }
        });
        lap(5);
        matmul({{&y.down, D.data()}}, in, M, pool);
        lap(6);
        rows(M, [&](int64_t t) {
            rms_norm(&D[t * E], y.post_ffn, &D[t * E], int(E), eps);
            add(&X[t * E], &D[t * E], int(E));
        });
        if (P) {
            in.resize(M, E);
            rows(M, [&](int64_t t) { in.set(t, &X[t * E]); });
            matmul({{&y.ple_gate, H.data()}}, in, M, pool);
            in.resize(M, P);
            rows(M, [&](int64_t t) {
                float *h = &H[t * P];
                gelu(h, int(P));
                for (int64_t i = 0; i < P; ++i) h[i] *= ple[size_t(t) * ple_step + i];
                in.set(t, h);
            });
            matmul({{&y.ple_out, D.data()}}, in, M, pool);
            rows(M, [&](int64_t t) {
                rms_norm(&D[t * E], y.ple_norm, &D[t * E], int(E), eps);
                add(&X[t * E], &D[t * E], int(E));
            });
        }
        if (y.scale != 1) rows(M, [&](int64_t t) { for (int64_t i = 0; i < E; ++i) X[t * E + i] *= y.scale; });
        lap(7);
    }

    // Tiempo por fase, solo para benchmarks/gemma4/text_bench.cpp.
    double phase[8]{};

private:
#ifdef EDGE_GEMMA_PROFILE
    std::chrono::steady_clock::time_point mark;
    void lap(int i) {
        const auto now = std::chrono::steady_clock::now();
        if (i >= 0) phase[i] += std::chrono::duration<double, std::milli>(now - mark).count();
        mark = now;
    }
#else
    void lap(int) {}
#endif
    struct Turn { std::vector<float> speed, cs, sn; } turns[2];     // globales y locales
    Attention attention;
    Q8Rows in;
    std::vector<float> H, Q, K, V, A, D, G, U;
};
} // namespace edge::gemma4
