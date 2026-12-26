// Atención global de la lectura con NPU (reader.hpp). Crece con el texto: con 8192 tokens era más de la mitad
// del tiempo de la CPU mientras la NPU esperaba.
//
// Las claves se dividen en bloques fijos de kOld posiciones. El bloque de cada token, aún sin acabar, lo hace la
// CPU (look, en memory.hpp). Los anteriores ya no cambian, y con cada uno:
//
//   1. NPU: C = K · Qᵀ. Las claves van en A para que C salga con cuatro consultas juntas por clave.
//   2. CPU: exponencial, y pesos en INT8 con dos pasadas, el valor y su resto (weigh).
//   3. NPU: los pesos por V.
//   4. CPU: suma al resultado de los demás bloques (collect y attention_join).
//
// Los productos son exactos y qué bloques ve un token solo depende de su posición: con NPU, sin ella y se corte
// como se corte el texto salen los mismos bits. K y V son los INT8 de la KV, copiados en el orden de la NPU.
#pragma once
#include "memory.hpp"
#include "../qwen35/runner.hpp"
#include <mutex>

namespace edge::gemma4 {
constexpr int kOld = 1024, kAsk = 32;           // claves por bloque y consultas por grupo de B
constexpr int kWide512 = 512;                   // dimensión por cabeza de las capas globales
static_assert(kOld % kCell == 0);

// Copia de un bloque ya completo. A [d/16][clave][16] para puntuar; B [d/32][clave/32][32 dim][32 claves] para sumar.
struct Old {
    float top = 1;                              // la mayor escala de V
    qwen35::half share[kOld];                   // las demás, respecto a ella
    const float *ks{};
};
inline void lay_block(const Kv &kv, int64_t at, int8_t *a, int8_t *b, Old &o) {
    const int d = kv.dim;
    const int8_t *k = &kv.k[size_t(at) * d], *v = &kv.v[size_t(at) * d];
    for (int n = 0; n < kOld; ++n) {
        const int8_t *from = k + size_t(n / 4) * 4 * d + n % 4 * 4;
        for (int i = 0; i < d; i += 4) std::memcpy(a + size_t(i / 16) * 16 * kOld + n * 16 + i % 16, from + size_t(i) * 4, 4);
    }
    for (int i = 0; i < d; i += 16) for (int n = 0; n < kOld; n += 4) {
        const int8_t *from = v + size_t(n / kCell) * kCell * d + size_t(i) * kCell + n % kCell * 16;
        int8_t *to = b + size_t(i / 32) * 32 * kOld + n / 32 * 1024 + i % 32 * 32 + n % 32;
        for (int j = 0; j < 16; ++j) std::memcpy(to + j * 32, from + j * 4, 4);
    }
    const float *vs = &kv.vs[at];
    o.ks = &kv.ks[at];
    o.top = *std::max_element(vs, vs + kOld);
    for (int n = 0; n < kOld; ++n) o.share[n] = qwen35::half(vs[n] / o.top);
}
// Consultas [r0, r1), múltiplos de 4, a B [r/32][d/32][32 consultas][32 dim].
inline void lay_queries(const int8_t *q, int r0, int r1, int d, int8_t *b) {
    for (int r = r0; r < r1; ++r) for (int i = 0; i < d; i += 32) std::memcpy(b + size_t(r / kAsk) * kAsk * d + i * 32 + r % kAsk * 32, q + size_t(r) * d + i, 32);
}

// Puntuaciones c [clave][4 consultas] a pesos INT8 por la escala de su valor. by: 1024 * log2(e) por la escala de
// cada consulta. to[r]: su fila, 16 claves seguidas y las siguientes step bytes después; el resto va low bytes más allá.
struct Weighed { float top[4], sum[4], back[4]; };
inline Weighed weigh(const int32_t *c, const Old &o, const float by[4], int8_t *const to[4], size_t step, size_t low) {
    constexpr float kOctave = 1477.3197f;
    Weighed w;
#if defined(__aarch64__)
    using namespace qwen35;
    alignas(16) float s[kOld][4];
    alignas(16) float16_t g[4][kOld];
    const auto scale = vld1q_f32(by);
    auto best = vdupq_n_f32(-1e30f);
    for (int n = 0; n < kOld; n += 4) {
        __builtin_prefetch(c + n * 4 + 64, 0, 3);
        const auto k = vld1q_f32(o.ks + n);
        const auto a = vmulq_laneq_f32(vcvtq_f32_s32(vld1q_s32(c + n * 4)), k, 0), b = vmulq_laneq_f32(vcvtq_f32_s32(vld1q_s32(c + n * 4 + 4)), k, 1);
        const auto d = vmulq_laneq_f32(vcvtq_f32_s32(vld1q_s32(c + n * 4 + 8)), k, 2), e = vmulq_laneq_f32(vcvtq_f32_s32(vld1q_s32(c + n * 4 + 12)), k, 3);
        best = vmaxq_f32(best, vmaxq_f32(vmaxq_f32(a, b), vmaxq_f32(d, e)));
        vst1q_f32(s[n], a); vst1q_f32(s[n + 1], b); vst1q_f32(s[n + 2], d); vst1q_f32(s[n + 3], e);
    }
    best = vmulq_f32(best, scale);
    const auto start = vsubq_f32(vdupq_n_f32(kFloatBase), best), least = vdupq_n_f32(kFloatBase - 24576);
    float32x4_t total[4];
    float16x8_t high[4];
    for (int r = 0; r < 4; ++r) { total[r] = vdupq_n_f32(0); high[r] = vdupq_n_f16(0); }
    for (int n = 0; n < kOld; n += 8) {
        const auto two = [&](int i) {
            const auto one = [&](int j) { return vreinterpretq_s16_f32(vmaxq_f32(vfmaq_f32(start, vld1q_f32(s[j]), scale), least)); };
            return vuzp1q_s16(one(n + i), one(n + i + 1));
        };
        const auto a = two(0), b = two(2), d = two(4), e = two(6);
        const auto l = vuzp1q_s16(a, b), m = vuzp1q_s16(d, e), x = vuzp2q_s16(a, b), y = vuzp2q_s16(d, e);
        const int16x8_t z[] = {vuzp1q_s16(l, m), vuzp1q_s16(x, y), vuzp2q_s16(l, m), vuzp2q_s16(x, y)};
        const auto share = vld1q_f16(o.share + n);
        for (int r = 0; r < 4; ++r) {
            const auto p = power(z[r]), f = vmulq_f16(p, share);
            total[r] = vaddq_f32(total[r], vaddq_f32(vcvt_f32_f16(vget_low_f16(p)), vcvt_high_f32_f16(p)));
            high[r] = vmaxq_f16(high[r], f);
            vst1q_f16(g[r] + n, f);
        }
    }
    vst1q_f32(w.top, vmulq_n_f32(best, 1 / kOctave));
    for (int r = 0; r < 4; ++r) {
        const float peak = vmaxvq_f16(high[r]);
        w.sum[r] = vaddvq_f32(total[r]);
        w.back[r] = peak * o.top / (127 * 254);
        const auto fit = vdupq_n_f16(float16_t(127 / peak)), rest = vdupq_n_f16(254);
        int8_t *y = to[r];
        for (int n = 0; n < kOld; n += 16, y += step) {
            const auto a = vmulq_f16(vld1q_f16(g[r] + n), fit), b = vmulq_f16(vld1q_f16(g[r] + n + 8), fit), i = vrndnq_f16(a), j = vrndnq_f16(b);
            const auto pair = [](float16x8_t x, float16x8_t z) { return vcombine_s8(vqmovn_s16(vcvtnq_s16_f16(x)), vqmovn_s16(vcvtnq_s16_f16(z))); };
            vst1q_s8(y, pair(i, j));
            vst1q_s8(y + low, pair(vmulq_f16(vsubq_f16(a, i), rest), vmulq_f16(vsubq_f16(b, j), rest)));
        }
    }
#else
    for (int r = 0; r < 4; ++r) {
        float top = -1e30f, peak = 0, g[kOld];
        for (int n = 0; n < kOld; ++n) top = std::max(top, float(c[n * 4 + r]) * o.ks[n] * by[r]);
        w.sum[r] = 0;
        for (int n = 0; n < kOld; ++n) {
            const float p = 1024 * std::exp2(std::max(-24576.f, float(c[n * 4 + r]) * o.ks[n] * by[r] - top) / 1024);
            w.sum[r] += p;
            peak = std::max(peak, g[n] = p * o.share[n]);
        }
        w.top[r] = top / kOctave;
        w.back[r] = peak * o.top / (127 * 254);
        for (int n = 0; n < kOld; ++n) {
            const float x = g[n] * 127 / peak, i = std::nearbyint(x);
            int8_t *y = to[r] + size_t(n / 16) * step + n % 16;
            y[0] = int8_t(i);
            y[low] = int8_t(std::lrint((x - i) * 254));
        }
    }
#endif
    return w;
}
// Filas [0, rows) de c [d/4][M][4] a F32: (valor * 254 + resto) * back. El resto de la fila r está en la r + low.
inline void collect(const int32_t *c, int M, int low, int rows, const float *back, float *y, int d) {
    for (int i = 0; i < d; i += 4, c += size_t(M) * 4) for (int r = 0; r < rows; ++r) {
        const int32_t *a = c + r * 4, *b = a + size_t(low) * 4;
#if defined(__aarch64__)
        __builtin_prefetch(a + size_t(M) * 8, 0, 3);
        __builtin_prefetch(b + size_t(M) * 8, 0, 3);
        vst1q_f32(y + size_t(r) * d + i, vmulq_n_f32(vcvtq_f32_s32(vmlaq_n_s32(vld1q_s32(b), vld1q_s32(a), 254)), back[r]));
#else
        for (int j = 0; j < 4; ++j) y[size_t(r) * d + i + j] = float(a[j] * 254 + b[j]) * back[r];
#endif
    }
}

// Los dos productos de cada tesela, como trabajo del ejecutor. Una ronda son hasta tres bloques, uno por núcleo.
class OldAttention final : public qwen35::Product {
    static constexpr int kCores = qwen35::kCores, kKinds = std::size(qwen35::kSizes), d = kWide512;
    struct Memory {
        int8_t *at{};
        qwen35::Buffer<int8_t> own;
#ifdef EDGE_NPU2
        rknn_tensor_mem *mem{};
#endif
    };
    static constexpr size_t kBlock = size_t(kOld) * d;
#ifdef EDGE_NPU2
    struct Context { rknn_matmul_ctx ctx{}; rknn_matmul_io_attr io{}; } score[kKinds][kCores], value[kKinds][kCores];
    using Views = std::vector<std::pair<rknn_matmul_ctx, rknn_tensor_mem *>>;
    Views views;
    rknn_tensor_mem *view(const Context &c, const Memory &m, size_t size) {
        auto *v = rknn_create_mem_from_fd(c.ctx, m.mem->fd, m.mem->virt_addr, uint32_t(size), 0);
        qwen35::require(v, "vista de la atención");
        views.push_back({c.ctx, v});
        return v;
    }
#endif
    struct Work {                               // por ranura
        int layer = 0, blocks = 0, round = 0, rows = 0, size = 0;
        bool summing = false;
        Memory q, w[kCores], c[kCores];         // consultas, pesos y salida de los dos productos
        float top[640], sum[640], scale[640];   // por fila: lo unido hasta ahora y la escala de la consulta
        Weighed part[kCores][160];
#ifdef EDGE_NPU2
        rknn_tensor_mem *vq[kKinds][kCores]{}, *vw[kKinds][kCores]{}, *vs[kKinds][kCores]{}, *vv[kKinds][kCores]{};
#endif
    };
    struct Layer {
        // Una reserva por bloque: si un contexto alterna dos vistas de la misma, RKNN usa la primera.
        std::vector<Memory> k, v;
        std::vector<Old> old;
        std::unique_ptr<std::once_flag[]> laid;
        std::vector<char> sent;
#ifdef EDGE_NPU2
        std::vector<std::array<rknn_tensor_mem *, kKinds>> vk, vv;
#endif
    };
    std::vector<std::unique_ptr<Work>> work;
    std::vector<Layer> layers;
    bool npu = false;
    std::vector<Memory *> all;

    void make(Memory &m, size_t bytes) {
#ifdef EDGE_NPU2
        if (npu) {
            m.mem = rknn_create_mem2(score[0][0].ctx, bytes, RKNN_FLAG_MEMORY_CACHEABLE);
            qwen35::require(m.mem && m.mem->virt_addr, "reserva de la atención");
            m.at = static_cast<int8_t *>(m.mem->virt_addr);
            all.push_back(&m);
            return;
        }
#endif
        m.own = qwen35::buffer<int8_t>(bytes);
        m.at = m.own.get();
    }
    static int queries(int size) { return qwen35::kSizes[size] * 8; }
    void release() {
#ifdef EDGE_NPU2
        for (auto &v : views) rknn_destroy_mem(v.first, v.second);
        for (auto *m : all) if (m->mem) rknn_destroy_mem(score[0][0].ctx, m->mem);
        for (auto *s : {&score, &value}) for (auto &k : *s) for (auto &c : k) if (c.ctx) { rknn_matmul_destroy(c.ctx); c.ctx = 0; }
        views.clear();
#endif
        all.clear();
        work.clear();
        layers.clear();
    }
    void reserve(int slots, int count, int blocks) {
        for (int i = 0; i < slots; ++i) {
            work.push_back(std::make_unique<Work>());
            auto &w = *work.back();
            const size_t most = size_t(queries(kKinds - 1));
            make(w.q, most * d);
            for (int c = 0; c < kCores; ++c) { make(w.w[c], 2 * most * kOld); make(w.c[c], std::max(most * kOld, 2 * most * d) * 4); }
        }
        layers.resize(size_t(count));
        for (auto &l : layers) {
            l.k.resize(size_t(blocks));
            l.v.resize(size_t(blocks));
            for (int b = 0; b < blocks; ++b) { make(l.k[b], kBlock); make(l.v[b], kBlock); }
            l.old.resize(size_t(blocks));
        }
#ifdef EDGE_NPU2
        if (!npu) return;
        for (auto &p : work) for (int k = 0; k < kKinds; ++k) for (int c = 0; c < kCores; ++c) {
            const auto &s = score[k][c], &v = value[k][c];
            p->vq[k][c] = view(s, p->q, s.io.B.size);
            p->vs[k][c] = view(s, p->c[c], s.io.C.size);
            p->vw[k][c] = view(v, p->w[c], v.io.A.size);
            p->vv[k][c] = view(v, p->c[c], v.io.C.size);
        }
        for (auto &l : layers) {
            l.vk.resize(size_t(blocks));
            l.vv.resize(size_t(blocks));
            for (int b = 0; b < blocks; ++b) for (int k = 0; k < kKinds; ++k) {
                l.vk[b][k] = view(score[k][b % kCores], l.k[b], kBlock);
                l.vv[b][k] = view(value[k][b % kCores], l.v[b], kBlock);
            }
        }
#endif
    }
    int most_blocks = 0;
    uint64_t taken = 0;

public:
    // Bytes para blocks bloques de count capas y slots ranuras.
    static uint64_t footprint(int slots, int count, int blocks) {
        const uint64_t most = uint64_t(queries(kKinds - 1)), slot = most * d + kCores * (2 * most * kOld + 4 * std::max<uint64_t>(most * kOld, 2 * most * d));
        return blocks ? slots * slot + 2 * kBlock * count * blocks : 0;
    }
    uint64_t device_bytes() const { return npu ? taken : 0; }
    ~OldAttention() override { release(); }
    // Antes de cada lectura que necesite need bloques. La primera reserva sitio para blocks, todo el contexto, en
    // count capas. Las copias se rehacen al usarse, porque la KV pudo cambiar. device: si puede ser en la NPU; si
    // no se puede o no cabe en budget bytes, se queda en memoria normal.
    void prepare(int slots, int count, int need, int blocks, bool device, uint64_t budget = ~uint64_t(0)) {
        if (need > most_blocks) {
            release();
            npu = false;
            taken = footprint(slots, count, blocks);
#ifdef EDGE_NPU2
            if (device && taken <= budget) try {
                for (int s = 0; s < 2; ++s) for (int k = 0; k < kKinds; ++k) for (int c = 0; c < kCores; ++c) {
                    auto &n = s ? value[k][c] : score[k][c];
                    rknn_matmul_info info{};
                    info.M = s ? 2 * queries(k) : kOld; info.K = s ? kOld : d; info.N = s ? d : queries(k);
                    info.type = RKNN_INT8_MM_INT8_TO_INT32;
                    info.B_layout = RKNN_MM_LAYOUT_NATIVE;
                    info.AC_layout = RKNN_MM_LAYOUT_NATIVE;
                    qwen35::require(!rknn_matmul_create(&n.ctx, &info, &n.io), "rknn_matmul_create");
                    qwen35::require(!rknn_matmul_set_core_mask(n.ctx, rknn_core_mask(1 << c)), "máscara de núcleo");
                    qwen35::require(int(n.io.A.size) == info.M * info.K && int(n.io.A.dims[1]) == info.M && int(n.io.B.size) == info.K * info.N &&
                                    int(n.io.B.dims[2]) == 32 && int(n.io.C.size) == info.M * info.N * 4 && int(n.io.C.dims[1]) == info.M, "diseño nativo inesperado");
                }
                npu = true;
                reserve(slots, count, blocks);
            } catch (const std::exception &e) {
                std::fprintf(stderr, "RKNN: %s. La atención se calcula en la CPU.\n", e.what());
                release();
                npu = false;
            }
#else
            (void)device; (void)budget;
#endif
            if (!npu) reserve(slots, count, blocks);
            most_blocks = blocks;
        }
        for (auto &l : layers) {
            l.laid = std::make_unique<std::once_flag[]>(size_t(std::max(1, most_blocks)));
            l.sent.assign(size_t(most_blocks), 0);
        }
    }
    bool device() const override { return npu; }
    const char *label() const override { return "atención"; }

    // Al empezar una tesela con rows tokens cuyo último token ve blocks bloques.
    void begin(const qwen35::Slot &s, int layer, int blocks, int rows) {
        auto &w = *work[s.index];
        w.layer = layer; w.blocks = blocks; w.rows = rows * 8; w.size = s.size; w.round = 0; w.summing = false;
    }
    float *top(const qwen35::Slot &s) { return work[s.index]->top; }
    float *sum(const qwen35::Slot &s) { return work[s.index]->sum; }
    void weights_ready(const qwen35::Slot &s) { work[s.index]->summing = true; }
    // Pasa a la ronda siguiente. false si no quedan bloques.
    bool next(const qwen35::Slot &s) { auto &w = *work[s.index]; w.summing = false; return ++w.round * kCores < w.blocks; }
    bool last(const qwen35::Slot &s) const { const auto &w = *work[s.index]; return (w.round + 1) * kCores >= w.blocks; }

    // Filas [r0, r1) de la tesela a B, y los bloques que falten por copiar. from: por dónde empezar, para repartir.
    void ask(const qwen35::Slot &s, const Kv &kv, const int8_t *q, const float *scale, int r0, int r1, int from) {
        auto &w = *work[s.index];
        auto &l = layers[w.layer];
        lay_queries(q, r0, r1, d, w.q.at);
        for (int r = r0; r < r1; ++r) w.scale[r] = 1477.3197f * scale[r];
        for (int i = 0; i < w.blocks; ++i) {
            const int b = (from + i) % w.blocks;
            std::call_once(l.laid[b], [&] { lay_block(kv, int64_t(b) * kOld, l.k[b].at, l.v[b].at, l.old[b]); });
        }
    }
    // Pesos de las filas [r0, r1). p0: posición del primer token de la tesela.
    void soften(const qwen35::Slot &s, int64_t p0, int r0, int r1) {
        auto &w = *work[s.index];
        const int R = queries(w.size);
        for (int c = 0; c < kCores; ++c) {
            const int b = w.round * kCores + c;
            if (b >= w.blocks) break;
            const auto *from = reinterpret_cast<const int32_t *>(w.c[c].at);
            for (int r = r0; r < r1; r += 4) {
                int8_t *to[4];
                for (int i = 0; i < 4; ++i) to[i] = w.w[c].at + size_t(r + i) * 16;
                if ((p0 + r / 8) / kOld > b) { w.part[c][r / 4] = weigh(from + size_t(r) * kOld, layers[w.layer].old[b], w.scale + r, to, size_t(R) * 32, size_t(R) * 16); continue; }
                // Este token aún no ve el bloque, otro de su tesela sí.
                w.part[c][r / 4] = {};
                for (int i = 0; i < 4; ++i) for (int n = 0; n < kOld / 16; ++n) for (int half = 0; half < 2; ++half) std::memset(to[i] + size_t(n) * R * 32 + size_t(half) * R * 16, 0, 16);
            }
        }
    }
    // Suma los bloques de la ronda a las filas [r0, r1) de y.
    void join(const qwen35::Slot &s, int r0, int r1, float *y) {
        auto &w = *work[s.index];
        const int R = queries(w.size);
        thread_local std::vector<float> part;
        part.resize(size_t(r1 - r0) * d);
        for (int c = 0; c < kCores && w.round * kCores + c < w.blocks; ++c) {
            float back[64];
            for (int r = r0; r < r1; ++r) back[r - r0] = w.part[c][r / 4].back[r % 4];
            collect(reinterpret_cast<const int32_t *>(w.c[c].at) + size_t(r0) * 4, 2 * R, R, r1 - r0, back, part.data(), d);
            for (int r = r0; r < r1; ++r) npu::attention_join(w.top[r], w.sum[r], y + size_t(r) * d, w.part[c][r / 4].top[r % 4], w.part[c][r / 4].sum[r % 4], &part[size_t(r - r0) * d], d);
        }
    }

    // ---- Producto en curso ----
    int chunks(const qwen35::Slot &s) const override {
        const auto &w = *work[s.index];
        return std::min(kCores, w.blocks - w.round * kCores) * ((w.summing ? d : queries(w.size)) / 64);
    }
    void multiply(qwen35::Slot &s, int i) override {
        auto &w = *work[s.index];
        auto &l = layers[w.layer];
        const int R = queries(w.size), each = (w.summing ? d : R) / 64, c = i / each, n = i % each * 64, b = w.round * kCores + c;
        auto *to = reinterpret_cast<int32_t *>(w.c[c].at);
        if (w.summing) qwen35::mul_i8(w.w[c].at, 2 * R, 2 * R, l.v[b].at, kOld, n, n + 64, to, false);
        else qwen35::mul_i8(l.k[b].at, kOld, kOld, w.q.at, d, n, n + 64, to, false);
    }
#ifdef EDGE_NPU2
    bool run(qwen35::Slot &s, int core) override {
        auto &w = *work[s.index];
        auto &l = layers[w.layer];
        const int b = w.round * kCores + core, k = w.size;
        if (b >= w.blocks) return true;
        auto &n = w.summing ? value[k][core] : score[k][core];
        auto *a = w.summing ? w.vw[k][core] : l.vk[b][k], *m = w.summing ? l.vv[b][k] : w.vq[k][core], *c = w.summing ? w.vv[k][core] : w.vs[k][core];
        if (!l.sent[b]) {                       // cada bloque es siempre del mismo núcleo, y de su hilo
            if (rknn_mem_sync(score[k][core].ctx, l.vk[b][k], RKNN_MEMORY_SYNC_TO_DEVICE) || rknn_mem_sync(value[k][core].ctx, l.vv[b][k], RKNN_MEMORY_SYNC_TO_DEVICE)) return false;
            l.sent[b] = 1;
        }
        return !rknn_mem_sync(n.ctx, w.summing ? a : m, RKNN_MEMORY_SYNC_TO_DEVICE) && !rknn_matmul_set_io_mem(n.ctx, a, &n.io.A) && !rknn_matmul_set_io_mem(n.ctx, m, &n.io.B) &&
               !rknn_matmul_set_io_mem(n.ctx, c, &n.io.C) && !rknn_matmul_run(n.ctx) && !rknn_mem_sync(n.ctx, c, RKNN_MEMORY_SYNC_FROM_DEVICE);
    }
#endif
    // Recalcula unas celdas de cada núcleo.
    bool exact(const qwen35::Slot &s) const override {
        const auto &w = *work[s.index];
        const auto &l = layers[w.layer];
        const int R = queries(w.size), K = w.summing ? kOld : d, M = w.summing ? 2 * R : kOld, N = w.summing ? d : w.rows;
        for (int c = 0; c < kCores && w.round * kCores + c < w.blocks; ++c) for (int t = 0; t < 2; ++t) {
            const int b = w.round * kCores + c, mark = t * 611 + b * 97 + w.round * 13, m = w.summing ? mark % w.rows + t * R : mark % kOld, n = (mark * 7 + 5) % N;
            const int8_t *x = (w.summing ? w.w[c].at : l.k[b].at) + m * 16, *y = (w.summing ? l.v[b].at : w.q.at) + size_t(n / 32) * 32 * K + n % 32 * 32;
            int32_t sum = 0;
            for (int k = 0; k < K; ++k) sum += int(x[size_t(k / 16) * 16 * M + k % 16]) * y[size_t(k / 32) * 1024 + k % 32];
            if (sum != reinterpret_cast<const int32_t *>(w.c[c].at)[size_t(n / 4) * M * 4 + m * 4 + n % 4]) return false;
        }
        return true;
    }
};
} // namespace edge::gemma4
