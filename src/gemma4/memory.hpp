// Memoria de la conversación (KV) y atención sobre ella, en el tipo unificado del motor: INT8 con una
// sola escala por fila. Es el mismo de las matrices y activaciones de la NPU, así que lo que lee la NPU,
// lo que guarda la KV y lo que consulta la CPU al escribir comparten formato y no hace falta otra copia.
// Q8_0, el de llama.cpp, lleva una escala cada 32 valores y obliga a pasar a F32 en cada una.
//
//   K [posición/4][d/4][4 posiciones][4 valores]
//   V [posición/64][d/16][posición/4][16 valores][4 posiciones]
//
// Con una sola escala mandan las dimensiones que en este modelo siempre son grandes, de 4 a 11 veces la
// media, y las demás pierden precisión. Por eso cada dimensión se divide antes por su tamaño típico
// (typical.hpp): V al guardarse, y se devuelve en la salida; K al guardarse, y Q se multiplica por lo mismo.
// El resultado exacto no cambia, solo el redondeo, que queda cerca del de Q8_0.
//
// Las capas locales solo miran 512 posiciones atrás: su KV es un anillo de kRing filas y no crece con
// el contexto. El margen sobre la ventana permite añadir bloques enteros y también retroceder:
// las propuestas rechazadas del borrador se descartan bajando la posición, sin copiar nada.
#pragma once
#include "quant.hpp"
#include "typical.hpp"
#include "../../backends/rknn/attention.hpp"
#include "../qwen35/dots.hpp"
#include "../qwen35/kernels.hpp"

namespace edge::gemma4 {
// kSpan: lo más que se lee de una vez (reader.hpp). kChunk: lote de la CPU.
constexpr int kWindow = 512, kChunk = 256, kSpan = 2048, kRing = kWindow + kSpan;
constexpr int kCell = 64, kPart = 16;           // posiciones por celda de V, y las que comparten escala de pesos

// Una fila a INT8 con una sola escala, que devuelve. La norma queda por debajo de 2^11: así un producto de
// dos filas no pasa de 2^22, el límite de los núcleos de dots.hpp.
inline float to_row(const float *x, int d, int8_t *y) {
    const float top = npu::peak(x, d), norm = std::sqrt(qwen35::dot(x, x, d));
    if (!(top > 0)) { std::memset(y, 0, size_t(d)); return 1; }
    const float scale = std::max(top / 127, norm / 2030), by = 1 / scale;
#if defined(__aarch64__)
    for (int i = 0; i < d; i += 16) {
        const auto one = [&](int j) { return vreinterpretq_s16_f32(vfmaq_n_f32(vdupq_n_f32(12582912.f), vld1q_f32(x + i + j), by)); };
        vst1q_s8(y + i, vuzp1q_s8(vreinterpretq_s8_s16(vuzp1q_s16(one(0), one(4))), vreinterpretq_s8_s16(vuzp1q_s16(one(8), one(12)))));
    }
#else
    for (int i = 0; i < d; ++i) y[i] = int8_t(std::lrint(x[i] * by));
#endif
    return scale;
}

struct Kv {
    int dim = 0;
    int64_t slots = 0;                          // múltiplo de kCell
    bool ring = false;
    Buffer<int8_t> k, v;
    Buffer<float> ks, vs;                       // escala de cada fila
    std::vector<float> big_k, big_v;            // tamaño típico de cada dimensión

    void create(int d, int64_t n, bool wraps) {
        dim = d;
        slots = (n + kCell - 1) / kCell * kCell;
        ring = wraps;
        k = zeros<int8_t>(size_t(slots) * d);
        v = zeros<int8_t>(size_t(slots) * d);
        ks = zeros<float>(size_t(slots));
        vs = zeros<float>(size_t(slots));
        big_k.assign(size_t(d), 1.f);
        big_v.assign(size_t(d), 1.f);
    }
    // Tamaños de la tabla para la capa l. Si no es del modelo previsto se quedan a 1.
    void sizes(size_t l) {
        const std::string_view t = l < std::size(kTypical) ? kTypical[l] : "";
        const size_t d = size_t(dim), h = d / 2;
        if (t.size() != h + d) return;
        const auto size = [](char c) { return std::exp2(float(c - 78) / 8); };
        for (size_t i = 0; i < h; ++i) big_k[i] = big_k[i + h] = size(t[i]);
        for (size_t i = 0; i < d; ++i) big_v[i] = size(t[h + i]);
    }
    int64_t slot(int64_t p) const { return ring ? p % slots : p; }
    // Hilos distintos pueden escribir posiciones distintas a la vez.
    void set(int64_t p, const float *key, const float *value) {
        set_key(p, key);
        set_value(p, value);
    }
    void set_key(int64_t p, const float *x) {
        int8_t q[512];
        const int64_t n = slot(p);
        float y[512];
        for (int i = 0; i < dim; ++i) y[i] = x[i] / big_k[i];
        ks[n] = to_row(y, dim, q);
        int8_t *to = &k[size_t(n / 4) * 4 * dim + n % 4 * 4];
        for (int i = 0; i < dim; i += 4) std::memcpy(to + i * 4, q + i, 4);
    }
    void set_value(int64_t p, const float *x) {
        int8_t q[512];
        const int64_t n = slot(p);
        float y[512];
        for (int i = 0; i < dim; ++i) y[i] = x[i] / big_v[i];
        vs[n] = to_row(y, dim, q);
        int8_t *to = &v[size_t(n / kCell) * kCell * dim + n % kCell / 4 * 64 + n % 4];
        for (int i = 0; i < dim; i += 16, to += 16 * kCell) for (int j = 0; j < 16; ++j) to[j * 4] = q[i + j];
    }
    // Una consulta a INT8. Devuelve su escala.
    float ask(const float *x, int8_t *q) const {
        float y[512];
        for (int i = 0; i < dim; ++i) y[i] = x[i] * big_k[i];
        return to_row(y, dim, q);
    }
    // Primera clave que ve una consulta en la posición p.
    int64_t first(int64_t p) const { return ring ? std::max<int64_t>(0, p - kWindow + 1) : 0; }
    uint64_t bytes() const { return uint64_t(slots) * (2 * dim + 8); }
};

// Lo que ocupa la KV de Gemma 4 E2B: 12 capas locales de 256 valores y 3 globales de 512.
constexpr uint64_t kv_size(int64_t ctx) { return 12 * uint64_t(kRing) * (2 * 256 + 8) + 3 * uint64_t(ctx + kCell) * (2 * 512 + 8); }

// Consultas ya en INT8: [token][cabeza][dim], con una escala por fila. Todas las cabezas comparten una
// KV. El token en la posición p ve las claves hasta p + extra - 1: extra es 1 en el modelo grande y 0 en
// el borrador, que no tiene clave propia.
// old: si no es 0, solo se miran las claves del bloque de old posiciones en que está el token.
struct Asked {
    const Kv &kv; const int8_t *q; const float *scale; int heads; int64_t p0; int extra, old = 0;
    int64_t first(int64_t p) const { return old ? p / old * old : kv.first(p); }
};
struct Part { std::vector<float> top, sum, acc; };

// Suma a part, para las filas [r0, r1) (múltiplos de 4 dentro del mismo token), las claves [a, b): a es
// múltiplo de kCell y el tramo no cruza el final del anillo. Empieza de cero.
inline void look(const Asked &j, int r0, int r1, int64_t a, int64_t b, Part &part) {
    constexpr float kOctave = 1477.3197f, none = -1e30f;        // 1024 * log2(e)
    const Kv &kv = j.kv;
    const int d = kv.dim, rows = r1 - r0;
    part.top.assign(rows, none);
    part.sum.assign(rows, 0.f);
    part.acc.assign(size_t(rows) * d, 0.f);
    for (int64_t t = a; t < b; t += kCell) {
        const int64_t at = kv.slot(t);
        const int8_t *k = &kv.k[size_t(at) * d], *v = &kv.v[size_t(at) * d];
        const float *ks = &kv.ks[at], *vs = &kv.vs[at];
        for (int r = r0; r < r1; r += 4) {
            const int64_t p = j.p0 + r / j.heads;
            // Claves de la celda que ve este token. Las demás aportan cero exacto: así el resultado no
            // depende de lo que otras filas del lote necesiten ni de propuestas descartadas.
            const int lo = int(std::clamp<int64_t>(j.first(p) - t, 0, kCell)), hi = int(std::clamp<int64_t>(p + j.extra - t, 0, kCell));
            if (lo >= hi) continue;
            const int from = lo / kPart * kPart, to = (hi + kPart - 1) / kPart * kPart;
            const int8_t *row[4];
            float *out[4], *tops = &part.top[r - r0], *sums = &part.sum[r - r0], by[4], most[4];
            for (int i = 0; i < 4; ++i) {
                row[i] = j.q + size_t(r + i) * d;
                out[i] = &part.acc[size_t(r - r0 + i) * d];
                by[i] = kOctave * j.scale[r + i];
            }
            alignas(16) float s[4][kCell];
            alignas(16) int8_t w[4][kCell];
            float back[kCell / kPart][4];
#if defined(__aarch64__)
            using namespace qwen35;
            const int32_t order[] = {0, 1, 2, 3};
            const auto inside = [&](int n) {
                const auto i = vaddq_s32(vld1q_s32(order), vdupq_n_s32(n));
                return vandq_u32(vcgeq_s32(i, vdupq_n_s32(lo)), vcltq_s32(i, vdupq_n_s32(hi)));
            };
            const auto base = vdupq_n_f32(kFloatBase);
            float32x4_t best[4];
            for (auto &x : best) x = vdupq_n_f32(none);
            for (int n = from; n < to; n += 8) {
                int32x4_t x[4][2];
                scores(row, k + size_t(n) * d, d, x);
                const float32x4_t scale[] = {vld1q_f32(ks + n), vld1q_f32(ks + n + 4)};
                const bool whole = n >= lo && n + 8 <= hi;
                const uint32x4_t see[] = {inside(n), inside(n + 4)};
                for (int i = 0; i < 4; ++i) for (int h = 0; h < 2; ++h) {
                    auto y = vmulq_f32(vsubq_f32(vreinterpretq_f32_s32(x[i][h]), base), scale[h]);
                    if (!whole) y = vbslq_f32(see[h], y, vdupq_n_f32(none));
                    best[i] = vmaxq_f32(best[i], y);
                    vst1q_f32(s[i] + n + h * 4, y);
                }
            }
            for (int i = 0; i < 4; ++i) most[i] = vmaxvq_f32(best[i]) * by[i];
#else
            for (int i = 0; i < 4; ++i) {
                most[i] = none;
                for (int n = from; n < to; ++n) {
                    int32_t x = 0;
                    for (int c = 0; c < d; ++c) x += row[i][c] * k[size_t(n / 4) * 4 * d + c / 4 * 16 + n % 4 * 4 + c % 4];
                    s[i][n] = n >= lo && n < hi ? float(x) * ks[n] : none;
                    most[i] = std::max(most[i], s[i][n]);
                }
                most[i] *= by[i];
            }
#endif
            for (int i = 0; i < 4; ++i) if (most[i] > tops[i]) {
                const float less = std::exp2(std::max(-60000.f, tops[i] - most[i]) / 1024);
                sums[i] *= less;
                for (int c = 0; c < d; ++c) out[i][c] *= less;
                tops[i] = most[i];
            }
            // Peso de cada clave por la escala de su valor, a INT8 con una escala por parte y fila.
            for (int i = 0; i < 4; ++i) {
#if defined(__aarch64__)
                const auto start = vdupq_n_f32(kFloatBase - tops[i]), least = vdupq_n_f32(kFloatBase - 24576);
                const auto fixed = [&](int n) { return vreinterpretq_s16_f32(vmaxq_f32(vfmaq_n_f32(start, vld1q_f32(s[i] + n), by[i]), least)); };
                auto total = vdupq_n_f32(0);
                for (int n = from; n < to; n += kPart) {
                    float16x8_t p[kPart / 8], g[kPart / 8];
                    auto high = vdupq_n_f16(0);
                    for (int h = 0; h < kPart / 8; ++h) {
                        const int m = n + h * 8;
                        p[h] = power(vuzp1q_s16(fixed(m), fixed(m + 4)));
                        if (m < lo || m + 8 > hi) p[h] = vreinterpretq_f16_u16(vandq_u16(vreinterpretq_u16_f16(p[h]), vuzp1q_u16(vreinterpretq_u16_u32(inside(m)), vreinterpretq_u16_u32(inside(m + 4)))));
                        total = vaddq_f32(total, vaddq_f32(vcvt_f32_f16(vget_low_f16(p[h])), vcvt_high_f32_f16(p[h])));
                        g[h] = vmulq_f16(p[h], vcvt_high_f16_f32(vcvt_f16_f32(vld1q_f32(vs + m)), vld1q_f32(vs + m + 4)));
                        high = vmaxq_f16(high, g[h]);
                    }
                    const float peak = vmaxvq_f16(high);
                    // Una parte que no llega a una millonésima de la fila no cambia nada.
                    if (!(peak > 1e-4f)) { back[n / kPart][i] = 0; std::memset(w[i] + n, 0, kPart); continue; }
                    const float fit = 127 / peak;
                    back[n / kPart][i] = 1 / fit;
                    int8x16_t q;
                    static_assert(kPart == 16);
                    const auto whole = [&](float16x8_t x) { return vreinterpretq_s8_f16(vaddq_f16(vcvt_high_f16_f32(vcvt_f16_f32(vmulq_n_f32(vcvt_f32_f16(vget_low_f16(x)), fit)), vmulq_n_f32(vcvt_high_f32_f16(x), fit)), vdupq_n_f16(1536))); };
                    q = vuzp1q_s8(whole(g[0]), whole(g[1]));
                    vst1q_s8(w[i] + n, q);
                }
                sums[i] += vaddvq_f32(total);
#else
                float total = 0;
                for (int n = from; n < to; n += kPart) {
                    float g[kPart], peak = 0;
                    for (int h = 0; h < kPart; ++h) {
                        const float p = n + h >= lo && n + h < hi ? 1024 * std::exp2(std::max(-24576.f, s[i][n + h] * by[i] - tops[i]) / 1024) : 0;
                        total += p;
                        g[h] = p * vs[n + h];
                        peak = std::max(peak, g[h]);
                    }
                    const float fit = peak > 1e-4f ? 127 / peak : 0;
                    back[n / kPart][i] = fit > 0 ? 1 / fit : 0;
                    for (int h = 0; h < kPart; ++h) w[i][n + h] = int8_t(std::lrint(g[h] * fit));
                }
                sums[i] += total;
#endif
            }
            for (int n = from; n < to; n += kPart) {
                const float *f = back[n / kPart];
                if (f[0] == 0 && f[1] == 0 && f[2] == 0 && f[3] == 0) continue;
#if defined(__aarch64__)
                qwen35::gather(w[0] + n, kCell, v + n * 16, kPart, kCell, d, f, out);
#else
                for (int i = 0; i < 4; ++i) for (int c = 0; c < d; ++c) {
                    int32_t x = 0;
                    for (int h = n; h < n + kPart; ++h) x += w[i][h] * v[size_t(c / 16) * 16 * kCell + h / 4 * 64 + c % 16 * 4 + h % 4];
                    out[i][c] += f[i] * float(x);
                }
#endif
            }
        }
    }
    // Las puntuaciones van en 1/1024 de octava: attention_join espera logaritmos naturales.
    for (auto &t : part.top) t = t <= none ? -std::numeric_limits<float>::infinity() : t / kOctave;
}

// Atención causal de M tokens seguidos desde p0. q y out: [token][cabeza][dim].
//
// El resultado de un token no depende del lote ni de los hilos: las claves se suman por tramos fijos de
// posiciones absolutas y los tramos se unen en orden. Si no, el redondeo cambiaría entre comprobar
// cuatro propuestas juntas y calcularlas de una en una, y el borrador cambiaría el texto.
class Attention {
public:
    explicit Attention(Pool &pool) : pool(pool) {}
#ifdef EDGE_GEMMA_PROFILE
    static inline std::function<void(const Kv &, const float *, int)> watch;    // cada lote de consultas
#endif

    void run(const Kv &kv, const float *q, int M, int heads, int64_t p0, int extra, float *out) {
        if (heads % 4) throw std::runtime_error("La atención necesita un múltiplo de cuatro cabezas");
        const int all = M * heads;
        qi.resize(size_t(all) * kv.dim);
        qs.resize(all);
        pool.split(all, all <= 64 ? 64 : 32, [&](int64_t a, int64_t b) { for (int64_t r = a; r < b; ++r) qs[r] = kv.ask(q + r * kv.dim, &qi[size_t(r) * kv.dim]); });
#ifdef EDGE_GEMMA_PROFILE
        if (watch) watch(kv, q, all);
#endif
        const Asked j{kv, qi.data(), qs.data(), heads, p0, extra};
        const int64_t lo = kv.first(p0), hi = p0 + M - 1 + extra;
        if (all <= 64 && hi - lo >= 256 && pool.size() > 1) {
            // Al escribir hay pocas consultas y muchas claves: se reparten las claves y se unen las sumas.
            pieces.clear();
            cut(kv, lo, hi, [&](int64_t a, int64_t b) { pieces.push_back({a, b}); });
            if (parts.size() < pieces.size()) parts.resize(pieces.size());
            std::atomic<int> next{0};
            pool.run([&](int) {
                for (int n; (n = next.fetch_add(1, std::memory_order_relaxed)) < int(pieces.size());) look(j, 0, all, pieces[n].a, pieces[n].b, parts[n]);
            });
            pool.split(all, std::max(4, all / pool.size()), [&](int64_t a, int64_t b) {
                for (int64_t r = a; r < b; ++r) {
                    float top = -std::numeric_limits<float>::infinity(), sum = 0, *y = out + r * kv.dim;
                    std::memset(y, 0, size_t(kv.dim) * 4);
                    for (size_t n = 0; n < pieces.size(); ++n)
                        npu::attention_join(top, sum, y, parts[n].top[r], parts[n].sum[r], &parts[n].acc[size_t(r) * kv.dim], kv.dim);
                    for (int c = 0; c < kv.dim; ++c) y[c] *= kv.big_v[c] / sum;
                }
            });
            return;
        }
        pool.split(all, all <= 64 ? 4 : 64, [&](int64_t a, int64_t b) { rows(j, int(a), int(b), out + a * kv.dim, size_t(kv.dim)); });
    }
    // Filas [r0, r1) en un solo hilo. stride: valores entre una fila de y y la siguiente. Con tops y sums los deja
    // ahí, uno por fila desde r0, para unir después más claves: falta finish.
    static void rows(const Asked &j, int r0, int r1, float *y, size_t stride, float *tops = nullptr, float *sums = nullptr) {
        thread_local Part part;
        const int d = j.kv.dim;
        std::vector<float> top(r1 - r0, -std::numeric_limits<float>::infinity()), sum(r1 - r0, 0.f);
        for (int r = 0; r < r1 - r0; ++r) std::memset(y + r * stride, 0, size_t(d) * 4);
        cut(j.kv, j.first(j.p0 + r0 / j.heads), j.p0 + (r1 - 1) / j.heads + j.extra, [&](int64_t a, int64_t b) {
            look(j, r0, r1, a, b, part);
            for (int r = 0; r < r1 - r0; ++r) npu::attention_join(top[r], sum[r], y + r * stride, part.top[r], part.sum[r], &part.acc[size_t(r) * d], d);
        });
        if (tops) { std::copy(top.begin(), top.end(), tops); std::copy(sum.begin(), sum.end(), sums); return; }
        finish(j.kv, r1 - r0, sum.data(), y, stride);
    }
    static void finish(const Kv &kv, int rows, const float *sum, float *y, size_t stride) {
        for (int r = 0; r < rows; ++r) for (int c = 0; c < kv.dim; ++c) y[r * stride + c] *= kv.big_v[c] / sum[r];
    }

private:
    struct Piece { int64_t a, b; };
    Pool &pool;
    std::vector<int8_t> qi;
    std::vector<float> qs;
    std::vector<Part> parts;                    // uno por tramo
    std::vector<Piece> pieces;

    // Tramos fijos que cubren [a, b): de 128 posiciones, y en las capas globales de 512 a partir de la
    // 4096. Empiezan en un múltiplo de kCell; lo que sobra por delante no lo ve nadie. El anillo mide un
    // múltiplo de 128, así que ningún tramo cruza su final.
    static_assert(kRing % 128 == 0 && 128 % kCell == 0 && kCell % kPart == 0);
    template <class F> static void cut(const Kv &kv, int64_t a, int64_t b, F &&fn) {
        a = a / kCell * kCell;
        while (a < b) {
            const int64_t step = kv.ring || a < 4096 ? 128 : 512, e = std::min(b, (a / step + 1) * step);
            fn(a, e);
            a = e;
        }
    }
};
} // namespace edge::gemma4
