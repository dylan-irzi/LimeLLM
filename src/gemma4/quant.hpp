// Cálculo propio con pesos cuantizados de GGUF: BF16, Q4_0 y Q8_0. No usa ggml.
//
// Los pesos Q4_0 y Q8_0 se multiplican con activaciones cuantizadas a Q8_0, igual que llama.cpp en
// CPU. Al cargar se agrupan de cuatro en cuatro filas (pack): cada panel se lee seguido de la RAM y
// sirve a hasta cuatro filas de activación a la vez. Al escribir manda la lectura de RAM, así que
// comprobar cuatro tokens en un lote cuesta poco más que calcular uno.
// En ARM con dotprod se usa NEON; en el resto, C++ portable para probar en PC.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
#define EDGE_GEMMA_SDOT 1
#endif

namespace edge::gemma4 {

enum class Wt : uint32_t { F32 = 0, F16 = 1, Q4_0 = 2, Q8_0 = 8, BF16 = 30 };

inline float half_to_float(uint16_t h) {
#if defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 f;
    std::memcpy(&f, &h, 2);
    return float(f);
#else
    const uint32_t sign = uint32_t(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f, man = h & 0x3ff, bits;
    if (exp == 0) {
        if (man == 0) bits = sign;
        else {                                  // subnormal
            int e = -1;
            do { ++e; man <<= 1; } while (!(man & 0x400));
            bits = sign | uint32_t(127 - 15 - e) << 23 | (man & 0x3ff) << 13;
        }
    } else if (exp == 31) bits = sign | 0x7f800000u | man << 13;
    else bits = sign | (exp + 112) << 23 | man << 13;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
#endif
}

inline uint16_t float_to_half(float f) {
#if defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 h = __fp16(f);
    uint16_t x;
    std::memcpy(&x, &h, 2);
    return x;
#else
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint16_t sign = uint16_t(x >> 16) & 0x8000;
    int32_t exp = int32_t((x >> 23) & 0xff) - 127 + 15;
    uint32_t man = x & 0x7fffff;
    if (((x >> 23) & 0xff) == 0xff) return uint16_t(sign | 0x7c00 | (man ? 0x200 : 0));
    if (exp >= 31) return uint16_t(sign | 0x7c00);
    if (exp <= 0) {
        if (exp < -10) return sign;
        man |= 0x800000;
        const int shift = 14 - exp;
        uint32_t half = man >> shift;
        const uint32_t rem = man & ((1u << shift) - 1), mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half & 1))) ++half;
        return uint16_t(sign | half);
    }
    uint32_t half = uint32_t(exp) << 10 | (man >> 13);
    const uint32_t rem = man & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (half & 1))) ++half;   // redondeo al par
    return uint16_t(sign | half);
#endif
}

// Memoria alineada a página y sin inicializar.
struct Free { void operator()(void *p) const { std::free(p); } };
template <class T> using Buffer = std::unique_ptr<T[], Free>;
template <class T> Buffer<T> buffer(size_t n) {
    auto *p = static_cast<T *>(std::aligned_alloc(4096, (n * sizeof(T) + 4095) / 4096 * 4096 + 4096));
    if (!p) throw std::bad_alloc();
    return Buffer<T>(p);
}
// A cero. Lo que no se toca no ocupa RAM.
template <class T> Buffer<T> zeros(size_t n) {
    auto *p = static_cast<T *>(std::calloc(n, sizeof(T)));
    if (!p) throw std::bad_alloc();
    return Buffer<T>(p);
}

// Grupo de hilos persistente. Cada token pide unos 300 repartos de pocas decenas de microsegundos:
// los hilos esperan girando y solo se duermen si no llega trabajo en unos milisegundos.
class Pool {
public:
    explicit Pool(int threads) : n_(std::max(1, threads)) {
        for (int i = 1; i < n_; ++i) workers_.emplace_back([this, i] { loop(i); });
    }
    ~Pool() {
        stop_ = true;
        wake();
        for (auto &t : workers_) t.join();
    }
    Pool(const Pool &) = delete;
    Pool &operator=(const Pool &) = delete;

    int size() const { return n_; }

    // Ejecuta fn(hilo) en todos los hilos. fn no puede lanzar excepciones.
    template <class F> void run(F &&fn) {
        if (n_ == 1) { fn(0); return; }
        call_ = [](void *f, int i) { (*static_cast<std::remove_reference_t<F> *>(f))(i); };
        data_ = &fn;
        pending_.store(n_ - 1, std::memory_order_relaxed);
        wake();
        fn(0);
        while (pending_.load(std::memory_order_acquire)) relax();
    }
    // Reparte [0, total) en trozos de grain que cada hilo toma cuando queda libre: si el sistema
    // interrumpe un núcleo, los demás no lo esperan tanto.
    template <class F> void split(int64_t total, int64_t grain, F &&fn) {
        if (n_ == 1 || total <= grain) { if (total > 0) fn(int64_t(0), total); return; }
        std::atomic<int64_t> next{0};
        run([&](int) {
            for (int64_t a; (a = next.fetch_add(grain, std::memory_order_relaxed)) < total;) fn(a, std::min(total, a + grain));
        });
    }

private:
    static void relax() {
#if defined(__aarch64__)
        __asm__ __volatile__("yield");
#elif defined(__x86_64__)
        __builtin_ia32_pause();
#endif
    }
    void wake() {
        gen_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst)) {
            { std::lock_guard<std::mutex> g(m_); }
            cv_.notify_all();
        }
    }
    void loop(int id) {
        uint64_t seen = 0;
        for (;;) {
            int spins = 0;
            while (gen_.load(std::memory_order_acquire) == seen) {
                if (++spins < 200000) { relax(); continue; }
                std::unique_lock<std::mutex> lk(m_);
                sleeping_.fetch_add(1, std::memory_order_seq_cst);
                cv_.wait(lk, [&] { return gen_.load(std::memory_order_seq_cst) != seen; });
                sleeping_.fetch_sub(1, std::memory_order_seq_cst);
            }
            ++seen;
            if (stop_) return;
            call_(data_, id);
            pending_.fetch_sub(1, std::memory_order_release);
        }
    }

    int n_;
    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable cv_;
    void (*call_)(void *, int) = nullptr;
    void *data_ = nullptr;
    alignas(64) std::atomic<uint64_t> gen_{0};
    alignas(64) std::atomic<int> pending_{0};
    std::atomic<int> sleeping_{0};
    std::atomic<bool> stop_{false};
};

// Matriz de pesos: K valores de entrada y N de salida. raw apunta al GGUF, con N filas seguidas.
struct Mat {
    const uint8_t *raw = nullptr;
    Wt type = Wt::F32;
    int64_t K = 0, N = 0;
    uint64_t row_bytes = 0;
    // Paneles de cuatro filas: [K/32][4] escalas FP16 y [K/32] bloques de 64 (Q4_0) o 128 (Q8_0) bytes.
    Buffer<uint8_t> packed;
    size_t panel_bytes = 0;

    size_t head_bytes() const { return (size_t(K) / 32 * 8 + 63) / 64 * 64; }
    const uint8_t *panel(int64_t p) const { return packed.get() + size_t(p) * panel_bytes; }
};

inline Mat make_mat(const uint8_t *data, uint32_t type, int64_t K, int64_t N) {
    Mat m;
    m.raw = data;
    m.K = K;
    m.N = N;
    m.type = static_cast<Wt>(type);
    switch (m.type) {
        case Wt::BF16: m.row_bytes = uint64_t(K) * 2; break;
        case Wt::Q4_0: m.row_bytes = uint64_t(K) / 32 * 18; break;
        case Wt::Q8_0: m.row_bytes = uint64_t(K) / 32 * 34; break;
        default: throw std::runtime_error("tipo de peso no soportado en el motor propio: " + std::to_string(type));
    }
    if (K % 32) throw std::runtime_error("K no múltiplo de 32 en una matriz de pesos");
    return m;
}

// Agrupa las filas [4 p0, 4 p1). Q4_0 guarda en cada byte las columnas i (4 bits bajos) e i + 16 con
// signo; en ambos tipos van cuatro columnas seguidas de cada fila, que es lo que consume SDOT.
inline void pack_panels(Mat &m, int64_t p0, int64_t p1) {
    const int64_t blocks = m.K / 32;
    const bool q4 = m.type == Wt::Q4_0;
    const size_t cell = q4 ? 18 : 34;
    for (int64_t p = p0; p < p1; ++p) {
        uint8_t *to = m.packed.get() + size_t(p) * m.panel_bytes, *data = to + m.head_bytes();
        for (int r = 0; r < 4; ++r) {
            const uint8_t *from = m.raw + uint64_t(p * 4 + r) * m.row_bytes;
            for (int64_t b = 0; b < blocks; ++b, from += cell) {
                std::memcpy(to + (b * 4 + r) * 2, from, 2);
                if (q4) for (int g = 0; g < 4; ++g) for (int i = 0; i < 4; ++i) data[b * 64 + g * 16 + r * 4 + i] = from[2 + g * 4 + i] ^ 0x88;
                else for (int g = 0; g < 8; ++g) std::memcpy(data + b * 128 + g * 16 + r * 4, from + 2 + g * 4, 4);
            }
        }
    }
}
inline void pack(Mat &m, Pool &pool) {
    if (m.type == Wt::BF16) return;
    if (m.N % 4) throw std::runtime_error("N no múltiplo de 4 en una matriz de pesos");
    m.panel_bytes = m.head_bytes() + size_t(m.K) / 32 * (m.type == Wt::Q4_0 ? 64 : 128);
    m.packed = buffer<uint8_t>(size_t(m.N) / 4 * m.panel_bytes);
    pool.split(m.N / 4, 16, [&](int64_t a, int64_t b) { pack_panels(m, a, b); });
}

// Una fila a Q8_0 por bloques de 32, como ggml: escala guardada en FP16 y redondeo al más próximo.
inline void quantize_q8(const float *x, int64_t k, int8_t *q, float *d) {
    for (int64_t b = 0; b < k / 32; ++b, x += 32, q += 32) {
#if defined(__aarch64__)
        float32x4_t v[8];
        for (int i = 0; i < 8; ++i) v[i] = vld1q_f32(x + i * 4);
        auto top = vabsq_f32(v[0]);
        for (int i = 1; i < 8; ++i) top = vmaxq_f32(top, vabsq_f32(v[i]));
        const float step = vmaxvq_f32(top) / 127.f, inv = step != 0.f ? 1.f / step : 0.f;
        int32x4_t n[8];
        for (int i = 0; i < 8; ++i) n[i] = vcvtnq_s32_f32(vmulq_n_f32(v[i], inv));
        for (int h = 0; h < 2; ++h) {
            const auto lo = vcombine_s16(vmovn_s32(n[h * 4]), vmovn_s32(n[h * 4 + 1]));
            const auto hi = vcombine_s16(vmovn_s32(n[h * 4 + 2]), vmovn_s32(n[h * 4 + 3]));
            vst1q_s8(q + h * 16, vcombine_s8(vmovn_s16(lo), vmovn_s16(hi)));
        }
#else
        float top = 0.f;
        for (int i = 0; i < 32; ++i) top = std::max(top, std::fabs(x[i]));
        const float step = top / 127.f, inv = step != 0.f ? 1.f / step : 0.f;
        for (int i = 0; i < 32; ++i) q[i] = int8_t(std::nearbyint(x[i] * inv));
#endif
        d[b] = half_to_float(float_to_half(step));
    }
}

// Activaciones de M filas de K valores.
struct Q8Rows {
    int64_t K = 0;
    std::vector<int8_t> q;
    std::vector<float> d;               // un escalado por bloque
    void resize(int64_t rows, int64_t k) {
        K = k;
        if (q.size() < size_t(rows * k)) { q.resize(size_t(rows) * k); d.resize(size_t(rows) * (k / 32)); }
    }
    void set(int64_t row, const float *x) { quantize_q8(x, K, &q[size_t(row) * K], &d[size_t(row) * (K / 32)]); }
    const int8_t *row(int64_t r) const { return &q[size_t(r) * K]; }
    const float *scale(int64_t r) const { return &d[size_t(r) * (K / 32)]; }
};

#ifdef EDGE_GEMMA_SDOT
// Cuatro filas Q4_0 por cuatro activaciones: el caso de los lotes con borrador y de la lectura. Va en
// ensamblador porque GCC pone seguidas las sumas de cada acumulador, que dependen unas de otras;
// alternarlas ocupa las dos unidades del A76 (33 ciclos por bloque frente a 37).
inline void panel_dot4_q4(const uint8_t *p, size_t head, int64_t n, const int8_t *const *x, const float *const *d, float *const *y) {
    const uint8_t *w = p + head;
    const int8_t *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3];
    const float *d0 = d[0], *d1 = d[1], *d2 = d[2], *d3 = d[3];
    const float unit = 1.f / 16;                    // los 4 bits van en la parte alta del byte
    // Los acumuladores parten de 1,5 * 2^23 leído como entero: así pasar a F32 es una resta.
    const uint32_t magic = 0x4B400000;
#define EDGE_LO(wl, i) \
  "sdot v0.4s, " wl ", v24.4b[" i "]\n sdot v1.4s, " wl ", v26.4b[" i "]\n sdot v2.4s, " wl ", v28.4b[" i "]\n sdot v3.4s, " wl ", v30.4b[" i "]\n"
#define EDGE_HI(wh, i) \
  "sdot v0.4s, " wh ", v25.4b[" i "]\n sdot v1.4s, " wh ", v27.4b[" i "]\n sdot v2.4s, " wh ", v29.4b[" i "]\n sdot v3.4s, " wh ", v31.4b[" i "]\n"
    __asm__ __volatile__(
        "movi v4.4s, #0\n movi v5.4s, #0\n movi v6.4s, #0\n movi v7.4s, #0\n movi v12.16b, #0xf0\n dup v15.4s, %w[magic]\n"
        "1:\n"
        "ldp q16, q18, [%[w]], #32\n ldp q24, q25, [%[x0]], #32\n mov v0.16b, v15.16b\n ldp q26, q27, [%[x1]], #32\n mov v1.16b, v15.16b\n"
        "ldp q20, q22, [%[w]], #32\n ldp q28, q29, [%[x2]], #32\n mov v2.16b, v15.16b\n ldp q30, q31, [%[x3]], #32\n mov v3.16b, v15.16b\n"
        "and v17.16b, v16.16b, v12.16b\n shl v16.16b, v16.16b, #4\n and v19.16b, v18.16b, v12.16b\n shl v18.16b, v18.16b, #4\n"
        EDGE_LO("v16.16b", "0") EDGE_HI("v17.16b", "0")
        "and v21.16b, v20.16b, v12.16b\n shl v20.16b, v20.16b, #4\n ldr d13, [%[p]], #8\n prfm pldl1keep, [%[w], #512]\n"
        EDGE_LO("v18.16b", "1") EDGE_HI("v19.16b", "1")
        "and v23.16b, v22.16b, v12.16b\n shl v22.16b, v22.16b, #4\n fcvtl v13.4s, v13.4h\n"
        EDGE_LO("v20.16b", "2") EDGE_HI("v21.16b", "2")
        "ldr s8, [%[d0]], #4\n ldr s9, [%[d1]], #4\n ldr s10, [%[d2]], #4\n ldr s11, [%[d3]], #4\n"
        EDGE_LO("v22.16b", "3") EDGE_HI("v23.16b", "3")
        "fsub v0.4s, v0.4s, v15.4s\n fsub v1.4s, v1.4s, v15.4s\n fsub v2.4s, v2.4s, v15.4s\n fsub v3.4s, v3.4s, v15.4s\n"
        // (suma * escala del peso) * escala de la activación, en el mismo orden que panel_dot: así una fila
        // da lo mismo bit a bit sola que en un lote, y el borrador no puede cambiar el texto.
        "fmul v0.4s, v0.4s, v13.4s\n fmul v1.4s, v1.4s, v13.4s\n fmul v2.4s, v2.4s, v13.4s\n fmul v3.4s, v3.4s, v13.4s\n"
        "subs %[n], %[n], #1\n"
        "fmla v4.4s, v0.4s, v8.s[0]\n fmla v5.4s, v1.4s, v9.s[0]\n fmla v6.4s, v2.4s, v10.s[0]\n fmla v7.4s, v3.4s, v11.s[0]\n"
        "b.ne 1b\n"
        "ldr s8, %[unit]\n fmul v4.4s, v4.4s, v8.s[0]\n fmul v5.4s, v5.4s, v8.s[0]\n fmul v6.4s, v6.4s, v8.s[0]\n fmul v7.4s, v7.4s, v8.s[0]\n"
        "str q4, [%[y0]]\n str q5, [%[y1]]\n str q6, [%[y2]]\n str q7, [%[y3]]\n"
        : [w] "+r"(w), [p] "+r"(p), [n] "+r"(n), [x0] "+r"(x0), [x1] "+r"(x1), [x2] "+r"(x2), [x3] "+r"(x3), [d0] "+r"(d0), [d1] "+r"(d1), [d2] "+r"(d2), [d3] "+r"(d3)
        : [magic] "r"(magic), [unit] "m"(unit), [y0] "r"(y[0]), [y1] "r"(y[1]), [y2] "r"(y[2]), [y3] "r"(y[3])
        : "cc", "memory", "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v15","v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31");
#undef EDGE_LO
#undef EDGE_HI
}
#endif

// Producto de un panel de cuatro filas por R activaciones: y[r][0..3].
template <int R, bool Q4>
inline void panel_dot(const uint8_t *panel, size_t head, int64_t blocks, const int8_t *const *x, const float *const *d, float *const *y) {
#ifdef EDGE_GEMMA_SDOT
    // Variables sueltas: GCC 10 deja en memoria los acumuladores que van en una matriz.
    const auto *s = reinterpret_cast<const float16_t *>(panel);
    const auto *w = reinterpret_cast<const int8_t *>(panel + head);
    const auto high = vdupq_n_s8(int8_t(0xf0));
    auto f0 = vdupq_n_f32(0), f1 = f0, f2 = f0, f3 = f0;
    for (int64_t b = 0; b < blocks; ++b, w += Q4 ? 64 : 128) {
        __builtin_prefetch(w + 512);
        if constexpr (!Q4) __builtin_prefetch(w + 576);
        const auto zero = vdupq_n_s32(0);
        auto a0 = zero, a1 = zero, a2 = zero, a3 = zero, b0 = zero, b1 = zero;
        const auto l0 = vld1q_s8(x[0] + b * 32), h0 = vld1q_s8(x[0] + b * 32 + 16);
        auto l1 = l0, h1 = h0, l2 = l0, h2 = h0, l3 = l0, h3 = h0;
        if constexpr (R > 1) { l1 = vld1q_s8(x[1] + b * 32); h1 = vld1q_s8(x[1] + b * 32 + 16); }
        if constexpr (R > 2) { l2 = vld1q_s8(x[2] + b * 32); h2 = vld1q_s8(x[2] + b * 32 + 16); }
        if constexpr (R > 3) { l3 = vld1q_s8(x[3] + b * 32); h3 = vld1q_s8(x[3] + b * 32 + 16); }
#define EDGE_PANEL_STEP(i) { \
        int8x16_t lo, hi; \
        if constexpr (Q4) { const auto v = vld1q_s8(w + i * 16); lo = vshlq_n_s8(v, 4); hi = vandq_s8(v, high); } \
        else { lo = vld1q_s8(w + i * 16); hi = vld1q_s8(w + 64 + i * 16); } \
        a0 = vdotq_laneq_s32(a0, lo, l0, i); \
        if constexpr (R <= 2) b0 = vdotq_laneq_s32(b0, hi, h0, i); else a0 = vdotq_laneq_s32(a0, hi, h0, i); \
        if constexpr (R == 2) { a1 = vdotq_laneq_s32(a1, lo, l1, i); b1 = vdotq_laneq_s32(b1, hi, h1, i); } \
        if constexpr (R > 2) { a1 = vdotq_laneq_s32(a1, lo, l1, i); a1 = vdotq_laneq_s32(a1, hi, h1, i); \
                               a2 = vdotq_laneq_s32(a2, lo, l2, i); a2 = vdotq_laneq_s32(a2, hi, h2, i); } \
        if constexpr (R > 3) { a3 = vdotq_laneq_s32(a3, lo, l3, i); a3 = vdotq_laneq_s32(a3, hi, h3, i); } }
        EDGE_PANEL_STEP(0) EDGE_PANEL_STEP(1) EDGE_PANEL_STEP(2) EDGE_PANEL_STEP(3)
#undef EDGE_PANEL_STEP
        const auto k = vcvt_f32_f16(vld1_f16(s + b * 4));
        if constexpr (R <= 2) a0 = vaddq_s32(a0, b0);
        f0 = vfmaq_n_f32(f0, vmulq_f32(vcvtq_f32_s32(a0), k), d[0][b]);
        if constexpr (R == 2) a1 = vaddq_s32(a1, b1);
        if constexpr (R > 1) f1 = vfmaq_n_f32(f1, vmulq_f32(vcvtq_f32_s32(a1), k), d[1][b]);
        if constexpr (R > 2) f2 = vfmaq_n_f32(f2, vmulq_f32(vcvtq_f32_s32(a2), k), d[2][b]);
        if constexpr (R > 3) f3 = vfmaq_n_f32(f3, vmulq_f32(vcvtq_f32_s32(a3), k), d[3][b]);
    }
    constexpr float unit = Q4 ? 1.f / 16 : 1.f;     // los 4 bits van en la parte alta del byte
    vst1q_f32(y[0], vmulq_n_f32(f0, unit));
    if constexpr (R > 1) vst1q_f32(y[1], vmulq_n_f32(f1, unit));
    if constexpr (R > 2) vst1q_f32(y[2], vmulq_n_f32(f2, unit));
    if constexpr (R > 3) vst1q_f32(y[3], vmulq_n_f32(f3, unit));
#else
    float sum[R][4] = {};
    const uint8_t *w = panel + head;
    for (int64_t b = 0; b < blocks; ++b, w += Q4 ? 64 : 128) for (int j = 0; j < 4; ++j) {
        int8_t v[32];
        for (int g = 0; g < 4; ++g) for (int i = 0; i < 4; ++i) {
            const uint8_t c = w[g * 16 + j * 4 + i];
            v[g * 4 + i] = Q4 ? int8_t(int8_t(c << 4) >> 4) : int8_t(c);
            v[g * 4 + i + 16] = Q4 ? int8_t(int8_t(c) >> 4) : int8_t(w[64 + g * 16 + j * 4 + i]);
        }
        uint16_t h;
        std::memcpy(&h, panel + (b * 4 + j) * 2, 2);
        const float k = half_to_float(h);
        for (int r = 0; r < R; ++r) {
            int32_t z = 0;
            for (int i = 0; i < 32; ++i) z += int32_t(v[i]) * x[r][b * 32 + i];
            sum[r][j] += float(z) * k * d[r][b];
        }
    }
    for (int r = 0; r < R; ++r) for (int j = 0; j < 4; ++j) y[r][j] = sum[r][j];
#endif
}

// Producto en coma flotante de una fila BF16 por R activaciones.
template <int R> inline void bf16_dot(const uint8_t *w, int64_t K, const float *const *x, float *y) {
#if defined(__aarch64__)
    const auto *u = reinterpret_cast<const uint16_t *>(w);
    float32x4_t a[R], b[R];
    for (int r = 0; r < R; ++r) a[r] = b[r] = vdupq_n_f32(0);
    for (int64_t k = 0; k < K; k += 8) {
        const auto v = vld1q_u16(u + k);
        const auto lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v), 16)), hi = vreinterpretq_f32_u32(vshll_high_n_u16(v, 16));
        for (int r = 0; r < R; ++r) { a[r] = vfmaq_f32(a[r], lo, vld1q_f32(x[r] + k)); b[r] = vfmaq_f32(b[r], hi, vld1q_f32(x[r] + k + 4)); }
    }
    for (int r = 0; r < R; ++r) y[r] = vaddvq_f32(vaddq_f32(a[r], b[r]));
#else
    for (int r = 0; r < R; ++r) y[r] = 0;
    for (int64_t k = 0; k < K; ++k) {
        const uint32_t bits = uint32_t(w[k * 2] | w[k * 2 + 1] << 8) << 16;
        float v;
        std::memcpy(&v, &bits, 4);
        for (int r = 0; r < R; ++r) y[r] += v * x[r][k];
    }
#endif
}

// Y[r][n] = suma de W[n][k] * X[r][k], para r < M. X va por filas de K; Y, por filas de w.N.
inline void matmul_bf16(const Mat &w, int64_t N, const float *X, int64_t M, float *Y, Pool &pool) {
    pool.split(N, 32, [&](int64_t n0, int64_t n1) {
        for (int64_t m = 0; m < M; m += 4) {
            const int R = int(std::min<int64_t>(4, M - m));
            const float *x[4];
            for (int r = 0; r < R; ++r) x[r] = X + (m + r) * w.K;
            for (int64_t n = n0; n < n1; ++n) {
                float y[4];
                const uint8_t *row = w.raw + uint64_t(n) * w.row_bytes;
                if (R == 4) bf16_dot<4>(row, w.K, x, y);
                else if (R == 3) bf16_dot<3>(row, w.K, x, y);
                else if (R == 2) bf16_dot<2>(row, w.K, x, y);
                else bf16_dot<1>(row, w.K, x, y);
                for (int r = 0; r < R; ++r) Y[(m + r) * N + n] = y[r];
            }
        }
    });
}

// Paneles [p0, p1) de una matriz agrupada por M filas de activación, en tandas que caben en L2.
inline void mul_panels(const Mat &w, const Q8Rows &x, int64_t M, float *Y, int64_t p0, int64_t p1) {
    const size_t head = w.head_bytes();
    const int64_t blocks = w.K / 32, tile = 16;
    const bool q4 = w.type == Wt::Q4_0;
    for (int64_t t = 0; t < M; t += tile) for (int64_t p = p0; p < p1; ++p) {
        const uint8_t *panel = w.panel(p);
        for (int64_t m = t; m < std::min(M, t + tile); m += 4) {
            const int R = int(std::min<int64_t>(4, M - m));
            const int8_t *q[4];
            const float *d[4];
            float *y[4];
            for (int r = 0; r < R; ++r) { q[r] = x.row(m + r); d[r] = x.scale(m + r); y[r] = Y + (m + r) * w.N + p * 4; }
            if (q4) switch (R) {
#ifdef EDGE_GEMMA_SDOT
                case 4: panel_dot4_q4(panel, head, blocks, q, d, y); break;
#else
                case 4: panel_dot<4, true>(panel, head, blocks, q, d, y); break;
#endif
                case 3: panel_dot<3, true>(panel, head, blocks, q, d, y); break;
                case 2: panel_dot<2, true>(panel, head, blocks, q, d, y); break;
                default: panel_dot<1, true>(panel, head, blocks, q, d, y);
            } else switch (R) {
                case 4: panel_dot<4, false>(panel, head, blocks, q, d, y); break;
                case 3: panel_dot<3, false>(panel, head, blocks, q, d, y); break;
                case 2: panel_dot<2, false>(panel, head, blocks, q, d, y); break;
                default: panel_dot<1, false>(panel, head, blocks, q, d, y);
            }
        }
    }
}
// Varias matrices con la misma entrada en un solo reparto.
struct Product { const Mat *w; float *y; };
inline void matmul(std::initializer_list<Product> list, const Q8Rows &x, int64_t M, Pool &pool) {
    int64_t all = 0;
    for (const auto &j : list) all += j.w->N / 4;
    pool.split(all, std::max<int64_t>(4, all / (pool.size() * 8)), [&](int64_t a, int64_t b) {
        for (const auto &j : list) {
            const int64_t n = j.w->N / 4;
            if (a < n && b > 0) mul_panels(*j.w, x, M, j.y, std::max<int64_t>(a, 0), std::min(b, n));
            a -= n;
            b -= n;
        }
    });
}
}  // namespace edge::gemma4
