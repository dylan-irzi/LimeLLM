// Texto de Gemma 4 E2B con cálculo propio: sin llama.cpp ni ggml.
// Replica el grafo de llama.cpp (src/models/gemma4.cpp, revisión fijada) para el caso denso:
//   - embedding escalado por sqrt(n_embd) y PLE (embedding por capa) con su proyección;
//   - 35 capas (layers.hpp). Las 15 primeras escriben KV; las 20 últimas leen la de las capas 13 y 14,
//     así que al leer texto solo hacen falta para el último token;
//   - salida con RMS y matriz ligada al embedding. El recorte final (softcap) no cambia el orden de los
//     logits, así que la elección voraz lo omite.
#pragma once
#include "layers.hpp"
#include "../tokenizer/gemma4.hpp"
#include "../../backends/rknn/fast_head.hpp"
#include <fstream>

namespace edge::gemma4 {

// Un paso de entrada: id de token, o una fila de embedding ya calculada (imágenes). Con fila no se escala
// el embedding y la PLE usa la fila del token 0, como hace llama.cpp.
struct Input {
    int32_t id = 0;
    const float *row = nullptr;
};

// Quien lee los textos largos por las capas con KV propia. Lo hace reader.hpp con la NPU.
struct Front {
    virtual ~Front() = default;
    // M tokens (hasta kSpan) desde p0: escribe su KV y deja en state los out últimos estados.
    virtual void read(const Input *in, int M, int64_t p0, int out, float *state) = 0;
};

class Text {
public:
    static constexpr int kFew = 64;                 // con menos tokens no se usa Front
    Text(const std::string &path, int threads, int ctx)
        : pool(threads), weights(path), layers(pool), ctx_(ctx), tok_(weights.file) {
        if (ctx_ < 1) throw std::runtime_error("contexto no válido");
        if (weights.need("general.architecture").s != "gemma4") throw std::runtime_error("el GGUF no es gemma4");
        mark_ = weights.mark();
        load();
    }

    const tok::Gemma4 &tokenizer() const { return tok_; }
    int64_t vocab() const { return n_vocab_; }
    int64_t n_embd() const { return E_; }
    int64_t pos() const { return pos_; }
    int capacity() const { return ctx_; }
    // Última KV propia de cada tipo: la que leen las capas compartidas y el borrador.
    const Kv &shared_kv(bool local) const { return kv_[local ? kv_.size() - 2 : kv_.size() - 1]; }
    uint64_t kv_bytes() const { uint64_t n = 0; for (auto &k : kv_) n += k.bytes(); return n; }

    // Olvida lo que hay desde la posición p. Devuelve false si el anillo de las capas locales ya no
    // guarda las 511 posiciones anteriores a p.
    bool rewind(int64_t p) {
        if (p < 0 || p > pos_ || !reachable(p, written_)) return false;
        pos_ = p;
        return true;
    }
    void reset() { pos_ = written_ = 0; }

    // Añade n pasos y calcula el estado final de los últimos `outputs`: hidden(0) es el primero de ellos.
    void eval(const Input *in, int n, int outputs) {
        if (n <= 0 || outputs < 0 || outputs > n) throw std::runtime_error("nada que procesar");
        if (pos_ + n > ctx_) throw std::runtime_error("La conversación supera el contexto de " + std::to_string(ctx_));
        hidden_.resize(size_t(outputs) * E_);
        for (int done = 0; done < n;) {
            const int m = std::min(front_ && n - done >= kFew ? kSpan : kChunk, n - done), left = n - done - m;
            const int out = std::clamp(outputs - left, 0, m);
            run(in + done, m, out, hidden_.data() + size_t(std::max(0, outputs - left - out)) * E_);
            done += m;
            pos_ += m;
            written_ = std::max(written_, pos_);
        }
    }
    const float *hidden(int row) const { return &hidden_[size_t(row) * E_]; }

    // Opcional. Quien lo da puede retirarlo con nullptr cuando ya no queda texto largo.
    void use_front(Front *front) { front_ = front; }

    // Cabeza rápida opcional (backends/rknn/fast_head.hpp).
    void use_head(FastHead *head) {
        if (head && (head->width() != E_ || head->tokens() != n_vocab_ || !head->matches(embd_.raw, embd_.row_bytes)))
            throw std::runtime_error("La cabeza rápida es de otro modelo");
        head_ = head;
    }
    // Token más probable tras cada fila de hidden(), en orden, hasta la primera que contradice a
    // expect (expect[i] es lo que se propuso tras la fila i). Devuelve cuántas filas ha resuelto.
    int choose(int rows, const int32_t *expect, int32_t *out) {
        if (head_) for (int r = 0; r < rows; ++r) {
            if (!fast(hidden(r), out[r])) { full(hidden(r), 1, &out[r]); }
            if (r + 1 == rows || out[r] != expect[r]) return r + 1;
        }
        for (int r = 0; r < rows; r += 4) full(hidden(r), std::min(4, rows - r), out + r);
        int n = 1;
        while (n < rows && out[n - 1] == expect[n - 1]) ++n;
        return n;
    }
    // Logits completos de una fila, con el recorte final. Para pruebas.
    void logits(const float *h, std::vector<float> &out) {
        out.resize(n_vocab_);
        Q8Rows x;
        x.resize(1, E_);
        x.set(0, h);
        pool.split(n_vocab_ / 4, 1024, [&](int64_t a, int64_t b) {
            for (int64_t i = a; i < b; ++i) score4(i * 4, x.row(0), x.scale(0), &out[i * 4]);
            if (softcap_ > 0) for (int64_t i = a * 4; i < b * 4; ++i) out[i] = softcap_ * std::tanh(out[i] / softcap_);
        });
    }

    // Lo que entra en la primera capa.
    void start_of(const Input &in, float *x) const {
        if (in.row) std::memcpy(x, in.row, size_t(E_) * 4);
        else embed(in.id, x);
    }
    // Embedding del token, escalado como a la entrada del modelo.
    void embed(int32_t id, float *x) const {
        if (id < 0 || id >= n_vocab_) throw std::runtime_error("token fuera del vocabulario");
        row(embd_, id, x, std::sqrt(float(E_)));
    }

    // PLE de un token para las capas [0, count): (su fila * sqrt(P) + proyección normalizada) / sqrt(2).
    // proj: la salida de per_layer_model_proj.
    void combine(const Input &in, const float *proj, float *to, int64_t count) const {
        thread_local std::vector<float> r;
        r.resize(P_ * L_);
        row(ple_embd_, in.row ? 0 : in.id, r.data(), std::sqrt(float(P_)));
        for (int64_t l = 0; l < count; ++l) {
            float *y = to + l * P_;
            qwen35::rms_norm(proj + l * P_, ple_norm_, y, int(P_), layers.eps * float(E_));
            for (int64_t i = 0; i < P_; ++i) y[i] = (y[i] + r[l * P_ + i]) * float(M_SQRT1_2);
        }
    }
    // Para Front.
    const Layers &stack() const { return layers; }
    int context() const { return ctx_; }
    int own_layers() const { return int(kv_.size()); }

    // Guarda la KV de las posiciones [0, pos()) con una clave por posición (el token, o lo que
    // identifique una fila de imagen). Escribe un archivo aparte y lo renombra al final: un corte no
    // deja una KV a medias.
    void save(const std::string &path, const std::vector<int32_t> &keys) const {
        if (int64_t(keys.size()) < pos_ || !pos_) throw std::runtime_error("KV no guardable en este punto");
        const std::string part = path + ".tmp";
        std::ofstream f(part, std::ios::binary | std::ios::trunc);
        State s{};
        std::memcpy(s.magic, kMagic, 8);
        s.model = mark_;
        s.tokens = uint64_t(pos_);
        s.written = uint64_t(written_);
        s.ring = kRing;
        s.layers = uint32_t(kv_.size());
        uint64_t sum = check(reinterpret_cast<const uint8_t *>(keys.data()), size_t(pos_) * 4, s.model ^ s.tokens ^ s.written << 32);
        spans(pos_, written_, [&](uint8_t *p, size_t n) { sum = check(p, n, sum); });
        s.check = sum;
        f.write(reinterpret_cast<const char *>(&s), sizeof s);
        f.write(reinterpret_cast<const char *>(keys.data()), pos_ * 4);
        spans(pos_, written_, [&](uint8_t *p, size_t n) { f.write(reinterpret_cast<const char *>(p), std::streamsize(n)); });
        f.close();
        if (!f || std::rename(part.c_str(), path.c_str())) {
            std::remove(part.c_str());
            throw std::runtime_error("No se pudo guardar " + path);
        }
    }
    // Recupera de path el principio común con keys. Devuelve las posiciones reutilizadas; deja al menos
    // un token por calcular. 0 si no hay archivo, es de otro modelo o no comparte principio.
    // Un archivo que no es una KV de este motor es un error: guardar encima lo destruiría.
    int64_t restore(const std::string &path, const std::vector<int32_t> &keys) {
        reset();
        std::ifstream f(path, std::ios::binary);
        if (!f) return 0;
        State s{};
        f.read(reinterpret_cast<char *>(&s), sizeof s);
        if (!f || std::memcmp(s.magic, kMagic, 8)) throw std::runtime_error(path + " no es una KV del motor propio. Usa otra ruta en --kv-cache.");
        if (s.model != mark_ || s.ring != kRing || s.layers != kv_.size() || !s.tokens || s.tokens > s.written || s.written > uint64_t(1) << 20) return 0;
        const int64_t had = int64_t(s.tokens), written = int64_t(s.written);
        std::vector<int32_t> old(s.tokens);
        f.read(reinterpret_cast<char *>(old.data()), had * 4);
        int64_t same = 0;
        const int64_t most = std::min<int64_t>({had, int64_t(keys.size()) - 1, ctx_});
        while (same < most && old[same] == keys[same]) ++same;
        // Con más texto guardado que contexto pedido no cabe en las capas globales.
        if (!f || same <= 0 || had > ctx_ || !reachable(same, written)) return 0;
        uint64_t sum = check(reinterpret_cast<const uint8_t *>(old.data()), size_t(had) * 4, s.model ^ s.tokens ^ s.written << 32);
        spans(had, written, [&](uint8_t *p, size_t n) { f.read(reinterpret_cast<char *>(p), std::streamsize(n)); if (f) sum = check(p, n, sum); });
        if (!f || sum != s.check || f.peek() != std::ifstream::traits_type::eof()) return 0;     // incompleta o dañada: se recalcula
        written_ = written;
        pos_ = same;
        return same;
    }

    // Texto de un token como lo imprime llama.cpp: espacios marcados por U+2581 y bytes <0xHH>.
    std::string piece(int32_t id) const {
        if (id < 0 || id >= int32_t(tok_.vocab_size())) return {};
        const int32_t type = tok_.type(id);
        if (type == tok::kControl || type == tok::kUnknown) return {};
        const std::string &t = tok_.text(id);
        if (type == tok::kByte && t.size() == 6 && t.compare(0, 3, "<0x") == 0) {
            return std::string(1, char(std::stoi(t.substr(3, 2), nullptr, 16)));
        }
        std::string out;
        for (size_t i = 0; i < t.size(); ++i) {
            if (i + 2 < t.size() && t[i] == '\xE2' && t[i + 1] == '\x96' && t[i + 2] == '\x81') { out += ' '; i += 2; }
            else out += t[i];
        }
        return out;
    }

    Pool pool;                          // antes que layers, que lo usa
    double *phases() { return layers.phase; }

private:
    struct State { char magic[8]; uint64_t model, tokens, written, check; uint32_t ring, layers; };
    static constexpr const char *kMagic = "LIMEKV02";

    Weights weights;
    Layers layers;
    int ctx_;
    tok::Gemma4 tok_;
    uint64_t mark_ = 0;
    int64_t E_ = 0, P_ = 0, L_ = 0, n_vocab_ = 0;
    float softcap_ = 0;
    Mat embd_, ple_embd_, ple_proj_;
    const float *ple_norm_{}, *out_norm_{};
    std::vector<Kv> kv_;                // una por capa propia
    int64_t pos_ = 0, written_ = 0;     // siguiente posición, y la más alta escrita: el anillo ya perdió lo anterior a written_ - kRing
    std::vector<float> hidden_, ple_, ple_last_, proj_, start_;
    FastHead *head_ = nullptr;
    Front *front_ = nullptr;
    std::vector<float> scores_;
    Q8Rows out_;

    static bool reachable(int64_t p, int64_t written) { return std::max<int64_t>(0, p - kWindow + 1) >= std::max<int64_t>(0, written - kRing); }

    template <class F> void spans(int64_t n, int64_t written, F &&fn) const {
        for (auto &k : kv_) {
            const size_t rows = size_t(k.ring ? std::min(written, k.slots) : n), cells = (rows + kCell - 1) / kCell * kCell;
            for (auto *b : {k.k.get(), k.v.get()}) fn(reinterpret_cast<uint8_t *>(b), cells * k.dim);
            for (auto *b : {k.ks.get(), k.vs.get()}) fn(reinterpret_cast<uint8_t *>(b), rows * 4);
        }
    }
    static uint64_t check(const uint8_t *p, size_t n, uint64_t h) {
        for (; n >= 8; n -= 8, p += 8) { uint64_t x; std::memcpy(&x, p, 8); h = (h ^ x) * 0x9e3779b97f4a7c15ull; h ^= h >> 32; }
        for (; n; --n, ++p) h = (h ^ *p) * 1099511628211ull;
        return h;
    }

    void load() {
        L_ = weights.integer("gemma4.block_count");
        P_ = weights.integer("gemma4.embedding_length_per_layer_input");
        softcap_ = float(weights.real("gemma4.final_logit_softcapping", 0));
        layers.load(weights, "gemma4", P_);
        E_ = layers.E;
        const int64_t own = L_ - weights.integer("gemma4.attention.shared_kv_layers");
        if (P_ < 1 || own < 2 || own > L_ || !layers.list[own - 2].local || layers.list[own - 1].local) throw std::runtime_error("KV compartida no compatible");
        n_vocab_ = int64_t(weights.tensor("token_embd.weight").dims.at(1));
        embd_ = weights.matrix("token_embd.weight", E_, n_vocab_);
        if (embd_.type != Wt::Q8_0 || n_vocab_ % 4) throw std::runtime_error("La matriz de salida debe ser Q8_0");
        ple_embd_ = weights.matrix("per_layer_token_embd.weight", P_ * L_, n_vocab_);
        ple_proj_ = weights.matrix("per_layer_model_proj.weight", E_, P_ * L_);
        if (ple_proj_.type != Wt::BF16) throw std::runtime_error("per_layer_model_proj debe ser BF16");
        ple_norm_ = weights.vector("per_layer_proj_norm.weight", P_);
        out_norm_ = weights.vector("output_norm.weight", E_);
        kv_.resize(own);
        for (int64_t l = 0; l < own; ++l) {
            const auto &y = layers.list[l];
            kv_[l].create(y.dim, y.local ? kRing : ctx_, y.local);
            kv_[l].sizes(size_t(l));
            layers.add_kv(weights, l, kv_[l]);
        }
        for (int64_t l = own; l < L_; ++l) layers.list[l].read = &shared_kv(layers.list[l].local);
        layers.pack_all();
    }

    // Fila de una matriz de embedding, por factor.
    static void row(const Mat &m, int64_t r, float *out, float factor) {
        const uint8_t *p = m.raw + uint64_t(r) * m.row_bytes;
        const bool q4 = m.type == Wt::Q4_0;
        for (int64_t b = 0; b < m.K / 32; ++b, p += q4 ? 18 : 34, out += 32) {
            uint16_t h;
            std::memcpy(&h, p, 2);
            const float d = half_to_float(h) * factor;
            if (q4) for (int i = 0; i < 16; ++i) { out[i] = d * (int(p[2 + i] & 15) - 8); out[i + 16] = d * (int(p[2 + i] >> 4) - 8); }
            else for (int i = 0; i < 32; ++i) out[i] = d * int8_t(p[2 + i]);
        }
    }
    // PLE de M tokens para las capas [0, count).
    void project(const Input *in, const float *x, int M, int64_t count, std::vector<float> &to) {
        const int64_t W = P_ * count;
        proj_.resize(size_t(M) * W);
        to.resize(size_t(M) * W);
        matmul_bf16(ple_proj_, W, x, M, proj_.data(), pool);
        layers.rows(M, [&](int64_t t) { combine(in[t], &proj_[size_t(t) * W], &to[size_t(t) * W], count); });
    }

    // M tokens desde pos_. Los out últimos llegan a la salida.
    void run(const Input *in, int M, int out, float *hidden) {
        auto &X = layers.X;
        for (int t = 0; t < M; ++t) if (!in[t].row && (in[t].id < 0 || in[t].id >= n_vocab_)) throw std::runtime_error("token fuera del vocabulario");
        const int64_t own = int64_t(kv_.size());
        const int skip = M - out;
        const auto start = [&](const Input *from, int n) {
            X.resize(size_t(n) * E_);
            layers.rows(n, [&](int64_t t) { start_of(from[t], &X[t * E_]); });
        };
        if (front_ && M >= kFew) {
            if (out) { start(in + skip, out); project(in + skip, X.data(), out, L_, ple_last_); }
            layers.place(M, pos_);
            front_->read(in, M, pos_, out, X.data());
            for (int64_t l = own; out && l < L_; ++l) layers.run(l, out, pos_ + skip, skip, 1, &ple_last_[size_t(l) * P_], size_t(L_) * P_);
            for (int t = 0; t < out; ++t) qwen35::rms_norm(&X[size_t(t) * E_], out_norm_, hidden + size_t(t) * E_, int(E_), layers.eps);
            return;
        }
        start(in, M);
        const bool whole = skip == 0;
        // La proyección usa el embedding de entrada: va antes de que las capas cambien X.
        if (out && !whole) project(in + skip, &X[size_t(skip) * E_], out, L_, ple_last_);
        project(in, X.data(), M, whole ? L_ : own, ple_);
        layers.place(M, pos_);
        const size_t step = size_t(whole ? L_ : own) * P_;
        for (int64_t l = 0; l < own; ++l) layers.run(l, M, pos_, 0, 1, &ple_[size_t(l) * P_], step);
        if (!out) return;
        if (!whole) std::memmove(X.data(), &X[size_t(skip) * E_], size_t(out) * E_ * 4);
        for (int64_t l = own; l < L_; ++l)
            layers.run(l, out, pos_ + skip, skip, 1, whole ? &ple_[size_t(l) * P_] : &ple_last_[size_t(l) * P_], whole ? step : size_t(L_) * P_);
        for (int t = 0; t < out; ++t) qwen35::rms_norm(&X[size_t(t) * E_], out_norm_, hidden + size_t(t) * E_, int(E_), layers.eps);
    }

    // Cuatro filas seguidas de la matriz de salida por un estado.
    void score4(int64_t id, const int8_t *x, const float *d, float *y) const {
        const uint8_t *w = embd_.raw + uint64_t(id) * embd_.row_bytes;
        const size_t n = embd_.row_bytes;
#ifdef EDGE_GEMMA_SDOT
        auto sum = vdupq_n_f32(0);
        for (int64_t b = 0; b < E_ / 32; ++b, w += 34, x += 32) {
            const auto lo = vld1q_s8(x), hi = vld1q_s8(x + 16);
            const auto one = [&](const uint8_t *r) {
                const auto *q = reinterpret_cast<const int8_t *>(r + 2);
                return vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(q), lo), vld1q_s8(q + 16), hi);
            };
            const auto z = vpaddq_s32(vpaddq_s32(one(w), one(w + n)), vpaddq_s32(one(w + 2 * n), one(w + 3 * n)));
            auto h = vld1_dup_u16(reinterpret_cast<const uint16_t *>(w));
            h = vld1_lane_u16(reinterpret_cast<const uint16_t *>(w + n), h, 1);
            h = vld1_lane_u16(reinterpret_cast<const uint16_t *>(w + 2 * n), h, 2);
            h = vld1_lane_u16(reinterpret_cast<const uint16_t *>(w + 3 * n), h, 3);
            sum = vfmaq_n_f32(sum, vmulq_f32(vcvtq_f32_s32(z), vcvt_f32_f16(vreinterpret_f16_u16(h))), d[b]);
        }
        vst1q_f32(y, sum);
#else
        for (int r = 0; r < 4; ++r) {
            const uint8_t *p = w + size_t(r) * n;
            float s = 0;
            for (int64_t b = 0; b < E_ / 32; ++b, p += 34) {
                uint16_t h;
                std::memcpy(&h, p, 2);
                int32_t z = 0;
                for (int i = 0; i < 32; ++i) z += int32_t(int8_t(p[2 + i])) * x[b * 32 + i];
                s += float(z) * half_to_float(h) * d[b];
            }
            y[r] = s;
        }
#endif
    }
    // Matriz completa: hasta cuatro estados por cada pasada sobre los 408 MiB.
    void full(const float *h, int rows, int32_t *out) {
        out_.resize(rows, E_);
        for (int r = 0; r < rows; ++r) out_.set(r, h + size_t(r) * E_);
        struct alignas(64) Best { float v[4]; int32_t id[4]; };
        std::vector<Best> best(pool.size());
        std::atomic<int64_t> next{0};
        const int64_t all = n_vocab_ / 4, grain = 512;
        pool.run([&](int i) {
            Best b;
            for (int r = 0; r < 4; ++r) { b.v[r] = -INFINITY; b.id[r] = -1; }
            for (int64_t a; (a = next.fetch_add(grain)) < all;) for (int64_t n = a; n < std::min(all, a + grain); ++n) for (int r = 0; r < rows; ++r) {
                float y[4];
                score4(n * 4, out_.row(r), out_.scale(r), y);
                for (int k = 0; k < 4; ++k) if (y[k] > b.v[r]) { b.v[r] = y[k]; b.id[r] = int32_t(n * 4 + k); }
            }
            best[i] = b;
        });
        for (int r = 0; r < rows; ++r) {
            float v = -INFINITY;
            int32_t id = -1;
            for (const auto &b : best) if (b.id[r] >= 0 && (b.v[r] > v || (b.v[r] == v && b.id[r] < id))) { v = b.v[r]; id = b.id[r]; }
            if (id < 0 || !std::isfinite(v)) throw std::runtime_error("Logits inválidos");
            out[r] = id;
        }
    }
    // Criba con la cabeza rápida. Devuelve false si no garantiza el máximo.
    bool fast(const float *h, int32_t &out) {
        const int n = pool.size();
        scores_.resize(n_vocab_);
        head_->begin(h, n);
        pool.run([&](int i) { head_->turn(i, n); });
        head_->tables();
        pool.run([&](int i) { head_->scan(i, n); });
        if (!head_->merge(embd_.raw, embd_.row_bytes)) return false;
        pool.run([&](int i) { head_->refine(embd_.raw, embd_.row_bytes, i, n, scores_.data()); });
        out = head_->winner(scores_.data());
        return true;
    }
};
} // namespace edge::gemma4
