// Operaciones de CPU para Qwen3.5 / SenseNova-Decision: Gated DeltaNet, convolución,
// atención, normas y producto INT8. Sin dependencias de ggml ni de RKNN. Cada función
// tiene ruta escalar para probarla en PC.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace edge::qwen35 {

#if defined(__aarch64__)
// exp con reducción ln2 y polinomio de grado 6. Satura fuera de [-87, 88].
inline float32x4_t exp4(float32x4_t x) {
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.f)), vdupq_n_f32(-87.f));
    // Sumar 1,5 * 2^23 deja el entero más cercano en los bits bajos: evita dos conversiones lentas.
    const auto shift = vdupq_n_f32(12582912.f), z = vfmaq_n_f32(shift, x, 1.44269504f), k = vsubq_f32(z, shift);
    const auto r = vfmsq_n_f32(vfmsq_n_f32(x, k, 0.693145752f), k, 1.42860677e-6f), r2 = vmulq_f32(r, r);
    // 1 + r + r²/2 + r³/6 + r⁴/24 + r⁵/120, error relativo 3e-6
    const auto high = vfmaq_n_f32(vfmaq_n_f32(vdupq_n_f32(1.f / 6), r, 1.f / 24), r2, 1.f / 120);
    const auto p = vfmaq_f32(vaddq_f32(vdupq_n_f32(1), r), r2, vfmaq_f32(vdupq_n_f32(.5f), r, high));
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(vreinterpretq_s32_f32(z), 23)));
}
inline float32x4_t sigmoid4(float32x4_t x) {
    // El recíproco sale de su estimación y un paso de Newton: error relativo 2e-5.
    const auto y = vaddq_f32(vdupq_n_f32(1), exp4(vnegq_f32(x)));
    const auto e = vrecpeq_f32(y);
    return vmulq_f32(e, vrecpsq_f32(y, e));
}
// Productos escalares de cuatro filas r por cuatro x, de n valores: out[x][r]. Los acumuladores
// van en variables sueltas porque GCC 10 deja los de una matriz en memoria y tarda el doble.
__attribute__((always_inline)) inline void dots4x4(const float *const r[4], const float *const x[4], int n, float32x4_t out[4]) {
    const auto zero = vdupq_n_f32(0);
    auto a0 = zero, a1 = zero, a2 = zero, a3 = zero, b0 = zero, b1 = zero, b2 = zero, b3 = zero;
    auto c0 = zero, c1 = zero, c2 = zero, c3 = zero, d0 = zero, d1 = zero, d2 = zero, d3 = zero;
    for (int i = 0; i < n; i += 4) {
        const auto r0 = vld1q_f32(r[0] + i), r1 = vld1q_f32(r[1] + i), r2 = vld1q_f32(r[2] + i), r3 = vld1q_f32(r[3] + i);
        const auto a = vld1q_f32(x[0] + i), b = vld1q_f32(x[1] + i), c = vld1q_f32(x[2] + i), d = vld1q_f32(x[3] + i);
        a0 = vfmaq_f32(a0, r0, a); a1 = vfmaq_f32(a1, r1, a); a2 = vfmaq_f32(a2, r2, a); a3 = vfmaq_f32(a3, r3, a);
        b0 = vfmaq_f32(b0, r0, b); b1 = vfmaq_f32(b1, r1, b); b2 = vfmaq_f32(b2, r2, b); b3 = vfmaq_f32(b3, r3, b);
        c0 = vfmaq_f32(c0, r0, c); c1 = vfmaq_f32(c1, r1, c); c2 = vfmaq_f32(c2, r2, c); c3 = vfmaq_f32(c3, r3, c);
        d0 = vfmaq_f32(d0, r0, d); d1 = vfmaq_f32(d1, r1, d); d2 = vfmaq_f32(d2, r2, d); d3 = vfmaq_f32(d3, r3, d);
    }
    out[0] = vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3)); out[1] = vpaddq_f32(vpaddq_f32(b0, b1), vpaddq_f32(b2, b3));
    out[2] = vpaddq_f32(vpaddq_f32(c0, c1), vpaddq_f32(c2, c3)); out[3] = vpaddq_f32(vpaddq_f32(d0, d1), vpaddq_f32(d2, d3));
}
#endif

inline float dot(const float *a, const float *b, int n) {
    int i = 0;
    float s = 0;
#if defined(__aarch64__)
    float32x4_t v[4];
    for (auto &x : v) x = vdupq_n_f32(0);
    for (; i + 16 <= n; i += 16) for (int j = 0; j < 4; ++j) v[j] = vfmaq_f32(v[j], vld1q_f32(a + i + 4 * j), vld1q_f32(b + i + 4 * j));
    s = vaddvq_f32(vaddq_f32(vaddq_f32(v[0], v[1]), vaddq_f32(v[2], v[3])));
#endif
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}
// y[m][n] = x[m] · w[n] para las filas de x y w, de K valores (múltiplo de 16).
inline void mul_f32(const float *w, int K, int N, const float *x, int M, float *y, size_t stride) {
    for (int n = 0; n < N; n += 4) for (int m = 0; m < M; m += 4) {
        const int cols = std::min(4, N - n), rows = std::min(4, M - m);
#if defined(__aarch64__)
        const float *a[4], *b[4];
        for (int i = 0; i < 4; ++i) { a[i] = w + size_t(n + std::min(i, cols - 1)) * K; b[i] = x + size_t(m + std::min(i, rows - 1)) * K; }
        float32x4_t s[4];
        dots4x4(a, b, K, s);
        for (int r = 0; r < rows; ++r) { float v[4]; vst1q_f32(v, s[r]); std::copy(v, v + cols, y + size_t(m + r) * stride + n); }
#else
        for (int r = 0; r < rows; ++r) for (int c = 0; c < cols; ++c) y[size_t(m + r) * stride + n + c] = dot(x + size_t(m + r) * K, w + size_t(n + c) * K, K);
#endif
    }
}
inline void add(float *y, const float *x, int n) { for (int i = 0; i < n; ++i) y[i] += x[i]; }

// y = x * w / rms(x). w puede ser nulo.
inline void rms_norm(const float *x, const float *w, float *y, int n, float eps) {
    const float s = 1 / std::sqrt(dot(x, x, n) / n + eps);
    if (w) for (int i = 0; i < n; ++i) y[i] = x[i] * w[i] * s;
    else for (int i = 0; i < n; ++i) y[i] = x[i] * s;
}

// y = (x - media) / desviación * w + b
inline void layer_norm(const float *x, const float *w, const float *b, float *y, int n, float eps) {
    double sum = 0;
    for (int i = 0; i < n; i += 64) { float s = 0; for (int j = i; j < std::min(n, i + 64); ++j) s += x[j]; sum += s; }
    const float mean = float(sum / n);
    for (int i = 0; i < n; ++i) y[i] = x[i] - mean;
    const float s = 1 / std::sqrt(dot(y, y, n) / n + eps);
    for (int i = 0; i < n; ++i) y[i] = y[i] * s * w[i] + b[i];
}

// y *= silu(x), y = silu(x), y *= sigmoid(x). n múltiplo de 4.
inline void mul_silu(float *y, const float *x, int n) {
#if defined(__aarch64__)
    for (int i = 0; i < n; i += 4) { const auto v = vld1q_f32(x + i); vst1q_f32(y + i, vmulq_f32(vld1q_f32(y + i), vmulq_f32(v, sigmoid4(v)))); }
#else
    for (int i = 0; i < n; ++i) y[i] *= x[i] / (1 + std::exp(-x[i]));
#endif
}
inline void silu(float *x, int n) {
#if defined(__aarch64__)
    for (int i = 0; i < n; i += 4) { const auto v = vld1q_f32(x + i); vst1q_f32(x + i, vmulq_f32(v, sigmoid4(v))); }
#else
    for (int i = 0; i < n; ++i) x[i] /= 1 + std::exp(-x[i]);
#endif
}
// x = gelu(x) con su aproximación por tanh, que es x * sigmoid(2 z). n múltiplo de 4.
inline void gelu(float *x, int n) {
    constexpr float a = 1.5957691216f, b = 0.044715f;       // 2 * raíz(2 / pi)
#if defined(__aarch64__)
    for (int i = 0; i < n; i += 4) {
        const auto v = vld1q_f32(x + i), z = vmulq_n_f32(vmulq_f32(v, vfmaq_n_f32(vdupq_n_f32(1), vmulq_f32(v, v), b)), a);
        vst1q_f32(x + i, vmulq_f32(v, sigmoid4(z)));
    }
#else
    for (int i = 0; i < n; ++i) x[i] /= 1 + std::exp(-a * (x[i] + b * x[i] * x[i] * x[i]));
#endif
}
inline void mul_sigmoid(float *y, const float *x, int n) {
#if defined(__aarch64__)
    for (int i = 0; i < n; i += 4) vst1q_f32(y + i, vmulq_f32(vld1q_f32(y + i), sigmoid4(vld1q_f32(x + i))));
#else
    for (int i = 0; i < n; ++i) y[i] /= 1 + std::exp(-x[i]);
#endif
}

// Giro de TurboQuant (arXiv 2504.19874) para x, de K valores: signos fijos al azar, Hadamard por bloques y,
// si K = 3 * 2^n, la reflexión que mezcla los tres. Es ortogonal: si se giran igual las filas de una matriz
// y su entrada, el producto no cambia. Reparte los valores extremos entre todas las dimensiones, y así una
// sola escala INT8 por fila basta. El paper usa una matriz densa; Hadamard hace lo mismo con K log K sumas.
inline bool can_turn(int K) { const int h = K & -K; return h >= 16 && K <= 8192 && (K == h || K == 3 * h); }
inline void turn(float *x, int K) {
    static const auto flip = [] {
        std::array<uint32_t, 8192> s{};
        uint32_t g = 0x9E3779B9;
        for (auto &v : s) { g ^= g << 13; g ^= g >> 17; g ^= g << 5; v = g & 0x80000000u; }
        return s;
    }();
    const int h = K & -K;
    const float by = 1 / std::sqrt(float(h));
#if defined(__aarch64__)
    for (float *b = x; b < x + K; b += h) {
        const uint32_t *f = flip.data() + (b - x);
        for (int i = 0; i < h; i += 4) {                        // parejas a distancia 1 y 2, dentro del registro
            const auto v = vmulq_n_f32(vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(vld1q_f32(b + i)), vld1q_u32(f + i))), by);
            const auto a = vtrn1q_f32(v, v), c = vtrn2q_f32(v, v);
            const auto one = vreinterpretq_f64_f32(vtrn1q_f32(vaddq_f32(a, c), vsubq_f32(a, c)));
            const auto l = vreinterpretq_f32_f64(vdupq_laneq_f64(one, 0)), r = vreinterpretq_f32_f64(vdupq_laneq_f64(one, 1));
            vst1q_f32(b + i, vcombine_f32(vget_low_f32(vaddq_f32(l, r)), vget_low_f32(vsubq_f32(l, r))));
        }
        int w = 4;
        for (; w * 4 <= h; w *= 4) for (int i = 0; i < h; i += 4 * w) for (float *p = b + i; p < b + i + w; p += 4) {
            const auto a = vld1q_f32(p), c = vld1q_f32(p + w), d = vld1q_f32(p + 2 * w), e = vld1q_f32(p + 3 * w);
            const auto s = vaddq_f32(a, c), t = vsubq_f32(a, c), u = vaddq_f32(d, e), v = vsubq_f32(d, e);
            vst1q_f32(p, vaddq_f32(s, u)); vst1q_f32(p + w, vaddq_f32(t, v)); vst1q_f32(p + 2 * w, vsubq_f32(s, u)); vst1q_f32(p + 3 * w, vsubq_f32(t, v));
        }
        if (w < h) for (float *p = b; p < b + w; p += 4) {
            const auto a = vld1q_f32(p), c = vld1q_f32(p + w);
            vst1q_f32(p, vaddq_f32(a, c)); vst1q_f32(p + w, vsubq_f32(a, c));
        }
    }
#else
    for (int i = 0; i < K; ++i) x[i] *= flip[i] ? -by : by;
    for (int b = 0; b < K; b += h) for (int w = 1; w < h; w *= 2) for (int i = b; i < b + h; i += 2 * w) for (int j = i; j < i + w; ++j) {
        const float a = x[j], c = x[j + w];
        x[j] = a + c;
        x[j + w] = a - c;
    }
#endif
    if (K != h) for (int i = 0; i < h; ++i) {
        const float t = (x[i] + x[i + h] + x[i + 2 * h]) * (2 / 3.f);
        x[i] -= t;
        x[i + h] -= t;
        x[i + 2 * h] -= t;
    }
}

constexpr int kEdges = 4, kMostEdges = 32;          // por fila, según la matriz. Múltiplos de 4
// Aparta de la fila hasta cuatro valores de magnitud enorme (los pone a cero y los devuelve) y
// devuelve el máximo del resto. Las activaciones de este modelo tienen unas pocas
// dimensiones así: con ellas dentro, INT8 dejaría sin precisión a las demás. Los que no
// pasan de kWorth veces el resto se quedan: separarlos cuesta más de lo que aporta.
constexpr float kWorth = 1.25f;
inline float take_edges(float *x, int K, int16_t *dim, float *value, int edges = kEdges) {
    constexpr int B = 32;
    float top[512];
    const int blocks = K / B;
    auto measure = [&](int b) {
        const float *v = x + b * B;
#if defined(__aarch64__)
        auto m = vabsq_f32(vld1q_f32(v));
        for (int i = 4; i < B; i += 4) m = vmaxq_f32(m, vabsq_f32(vld1q_f32(v + i)));
        top[b] = vmaxvq_f32(m);
#else
        top[b] = 0;
        for (int i = 0; i < B; ++i) top[b] = std::max(top[b], std::fabs(v[i]));
#endif
    };
    for (int b = 0; b < blocks; ++b) measure(b);
    for (int e = 0; e < edges; ++e) {
        const int b = int(std::max_element(top, top + blocks) - top);
        int at = b * B;
        for (int i = at + 1; i < (b + 1) * B; ++i) if (std::fabs(x[i]) > std::fabs(x[at])) at = i;
        dim[e] = int16_t(at);
        value[e] = x[at];
        x[at] = 0;
        measure(b);
    }
    const float rest = *std::max_element(top, top + blocks);
    int keep = 0;
    while (keep < edges && std::fabs(value[keep]) > kWorth * rest) ++keep;
    const float most = keep < edges ? std::fabs(value[keep]) : rest;
    for (int e = keep; e < edges; ++e) { x[dim[e]] = value[e]; dim[e] = 0; value[e] = 0; }
    return most;
}

// C[n/4][m][4] = A * B^T exacto para las columnas [n0, n1) (múltiplos de 32), el mismo resultado
// que la NPU con sus mismos diseños: A [K/16][M][16], B [N/32][K/32][32][32]. b apunta a la columna 0.
// Solo las filas [0, rows). add: acumula sobre C (matrices partidas por K).
inline void mul_i8(const int8_t *a, int M, int rows, const int8_t *b, int K, int n0, int n1, int32_t *c, bool add) {
    const size_t col = size_t(M) * 16;
    for (int n = n0; n < n1; n += 4) {
        const int8_t *w = b + size_t(n / 32) * 32 * K + n % 32 * 32;
        for (int m = 0; m < rows; m += 4) {
            int32_t *out = c + size_t(n / 4) * M * 4 + m * 4;
            const int8_t *x = a + m * 16;
#if defined(__aarch64__)
            // Trae el panel siguiente mientras se calcula este: B se lee a saltos de 1 KiB.
            const int8_t *ahead = b + size_t(n / 32 + 1) * 32 * K + ((n % 32 / 4) * ((rows + 3) / 4) + m / 4) * (size_t(32) * K / (8 * ((rows + 3) / 4)));
            for (size_t i = 0, len = size_t(32) * K / (8 * ((rows + 3) / 4)); i < len; i += 64) __builtin_prefetch(ahead + i, 0, 2);
            int32x4_t s[4][4];
            for (auto &r : s) for (auto &v : r) v = vdupq_n_s32(0);
            const int8_t *y = w;
            for (int k = 0; k < K; k += 32, y += 1024) for (int half = 0; half < 2; ++half, x += col) {
                const auto x0 = vld1q_s8(x), x1 = vld1q_s8(x + 16), x2 = vld1q_s8(x + 32), x3 = vld1q_s8(x + 48);
                for (int j = 0; j < 4; ++j) {
                    const auto v = vld1q_s8(y + j * 32 + half * 16);
                    s[0][j] = vdotq_s32(s[0][j], x0, v);
                    s[1][j] = vdotq_s32(s[1][j], x1, v);
                    s[2][j] = vdotq_s32(s[2][j], x2, v);
                    s[3][j] = vdotq_s32(s[3][j], x3, v);
                }
            }
            for (int r = 0; r < std::min(4, rows - m); ++r) {
                auto v = vpaddq_s32(vpaddq_s32(s[r][0], s[r][1]), vpaddq_s32(s[r][2], s[r][3]));
                if (add) v = vaddq_s32(v, vld1q_s32(out + r * 4));
                vst1q_s32(out + r * 4, v);
            }
#else
            for (int r = 0; r < std::min(4, rows - m); ++r) for (int j = 0; j < 4; ++j) {
                int32_t s = 0;
                for (int k = 0; k < K; ++k) s += int(x[k / 16 * col + r * 16 + k % 16]) * w[size_t(k / 32) * 1024 + j * 32 + k % 32];
                out[r * 4 + j] = add ? out[r * 4 + j] + s : s;
            }
#endif
        }
    }
}

// Convolución causal de 4 pasos por canal. x tiene 3 filas de historia antes de la fila 0.
// w[paso][canal], del más antiguo al actual.
inline void conv4(const float *x, const float *const w[4], int rows, int n, float *y) {
    for (int m = 0; m < rows; ++m, x += n, y += n)
        for (int i = 0; i < n; ++i) y[i] = x[i] * w[0][i] + x[n + i] * w[1][i] + x[2 * n + i] * w[2][i] + x[3 * n + i] * w[3][i];
}

// Gated DeltaNet de una cabeza (S = 128). Por token:
//   M *= decay;  d = (v - M k) * beta;  M += d k^T;  y = M q
// Va en bloques de cuatro tokens. Los productos M K y M Q usan la M del principio del bloque y
// los tres tokens anteriores se corrigen con k·k y k·q, comunes a todas las filas. Así son tres
// productos de matrices en L1 en lugar de cuatro pasadas por M en cada token. El decaimiento se
// acumula en un factor común.
inline void gated_delta(float *state, const float *k, const float *q, const float *v,
                        const float *decay, const float *beta, int rows, float *y, size_t stride) {
    constexpr int S = 128;
    float g = 1;            // M real = g * state
    int t = 0;
#if defined(__aarch64__)
    while (t + 4 <= rows) {
        float gain[4], at = g;
        bool safe = true;
        for (int a = 0; a < 4; ++a) { at *= decay[t + a]; gain[a] = at; safe &= at > 1e-12f && at < 1e12f; }
        if (!safe) break;
        const float *kk = k + size_t(t) * S, *qq = q + size_t(t) * S;
        float ck[4][4], cq[4][4];
        for (int a = 0; a < 4; ++a) for (int b = a; b < 4; ++b) { ck[a][b] = dot(kk + a * S, kk + b * S, S); cq[a][b] = dot(kk + a * S, qq + b * S, S); }
        for (int j = 0; j < S; j += 4) {
            float *r = state + size_t(j) * S;
            float32x4_t sk[4], sq[4], d[4];
            const float *m[4] = {r, r + S, r + 2 * S, r + 3 * S}, *ks[4] = {kk, kk + S, kk + 2 * S, kk + 3 * S}, *qs[4] = {qq, qq + S, qq + 2 * S, qq + 3 * S};
            dots4x4(m, ks, S, sk);
            dots4x4(m, qs, S, sq);
            for (int b = 0; b < 4; ++b) {
                for (int a = 0; a < b; ++a) sk[b] = vfmaq_n_f32(sk[b], d[a], ck[a][b]);
                const auto delta = vmulq_n_f32(vfmsq_n_f32(vld1q_f32(v + size_t(t + b) * S + j), sk[b], gain[b]), beta[t + b]);
                d[b] = vmulq_n_f32(delta, 1 / gain[b]);
                for (int a = 0; a <= b; ++a) sq[b] = vfmaq_n_f32(sq[b], d[a], cq[a][b]);
                vst1q_f32(y + size_t(t + b) * stride + j, vmulq_n_f32(sq[b], gain[b]));
            }
            for (int i = 0; i < S; i += 4) {
                const auto k0 = vld1q_f32(kk + i), k1 = vld1q_f32(kk + S + i), k2 = vld1q_f32(kk + 2 * S + i), k3 = vld1q_f32(kk + 3 * S + i);
                auto row = [&](float *to, auto lane) {
                    constexpr int L = decltype(lane)::value;
                    auto x = vld1q_f32(to);
                    x = vfmaq_laneq_f32(x, k0, d[0], L); x = vfmaq_laneq_f32(x, k1, d[1], L);
                    x = vfmaq_laneq_f32(x, k2, d[2], L); x = vfmaq_laneq_f32(x, k3, d[3], L);
                    vst1q_f32(to, x);
                };
                row(r + i, std::integral_constant<int, 0>{}); row(r + S + i, std::integral_constant<int, 1>{});
                row(r + 2 * S + i, std::integral_constant<int, 2>{}); row(r + 3 * S + i, std::integral_constant<int, 3>{});
            }
        }
        g = gain[3];
        t += 4;
    }
#endif
    if (g != 1) for (int i = 0; i < S * S; ++i) state[i] *= g;
#if defined(__aarch64__)
    // Los últimos tokens completan un bloque con otros que no cambian nada.
    if (const int last = rows - t; last > 0 && last < 4) {
        float kk[4 * S]{}, qq[4 * S]{}, vv[4 * S]{}, yy[4 * S], dd[4] = {1, 1, 1, 1}, bb[4]{};
        std::memcpy(kk, k + size_t(t) * S, last * S * 4);
        std::memcpy(qq, q + size_t(t) * S, last * S * 4);
        std::memcpy(vv, v + size_t(t) * S, last * S * 4);
        std::copy(decay + t, decay + rows, dd);
        std::copy(beta + t, beta + rows, bb);
        if (*std::min_element(dd, dd + 4) > 1e-3f) {
            gated_delta(state, kk, qq, vv, dd, bb, 4, yy, S);
            for (int r = 0; r < last; ++r) std::memcpy(y + size_t(t + r) * stride, yy + r * S, S * 4);
            return;
        }
    }
#endif
    if (t == rows) return;
    // Un decaimiento que saldría del rango del F32.
    const float *kk = k + size_t(t) * S, *qq = q + size_t(t) * S;
    const float along = dot(kk, qq, S);
    for (int j = 0; j < S; ++j) {
        float *r = state + size_t(j) * S;
        for (int i = 0; i < S; ++i) r[i] *= decay[t];
        const float d = (v[size_t(t) * S + j] - dot(r, kk, S)) * beta[t];
        y[size_t(t) * stride + j] = dot(r, qq, S) + d * along;
        for (int i = 0; i < S; ++i) r[i] += d * kk[i];
    }
    ++t;
    if (t < rows) gated_delta(state, k + size_t(t) * S, q + size_t(t) * S, v + size_t(t) * S, decay + t, beta + t, rows - t, y + size_t(t) * stride, stride);
}

// Rotación de las primeras 2*half dimensiones: pares (i, i + half).
inline void rotate(float *x, const float *cs, const float *sn, int half) {
    for (int i = 0; i < half; ++i) {
        const float a = x[i], b = x[i + half];
        x[i] = a * cs[i] - b * sn[i];
        x[i + half] = a * sn[i] + b * cs[i];
    }
}

// Atención de una cabeza sin máscara: y = softmax(q K^T * scale) V. d múltiplo de 16.
// Recorre K y V en bloques de 32 posiciones, que caben en L1, y cada bloque sirve a todas las
// filas de q. work: rows redondeado a 4, por T + 3 valores.
inline void attend(const float *q, int rows, const float *K, const float *V, int T, int d, float scale, float *y, size_t stride, float *work) {
    const size_t row = T + 3;
#if defined(__aarch64__)
    constexpr int B = 32;
    for (int b = 0; b < T; b += B) for (int m = 0; m < rows; m += 4) {
        const float *x[4];
        for (int r = 0; r < 4; ++r) x[r] = q + size_t(std::min(m + r, rows - 1)) * d;
        for (int t = b; t < std::min(b + B, T); t += 4) {
            const float *k[4];
            for (int j = 0; j < 4; ++j) k[j] = K + size_t(std::min(t + j, T - 1)) * d;
            float32x4_t s[4];
            dots4x4(k, x, d, s);
            // Las posiciones de más caen en el margen de la fila y se anulan después.
            for (int r = 0; r < 4; ++r) vst1q_f32(work + (m + r) * row + t, vmulq_n_f32(s[r], scale));
        }
    }
    for (int r = 0; r < rows; ++r) {
        float *p = work + r * row;
        for (int t = T; t < T + 3; ++t) p[t] = -1e9f;
        const auto top = vdupq_n_f32(*std::max_element(p, p + T));
        auto sum = vdupq_n_f32(0);
        for (int t = 0; t < T; t += 4) { const auto e = exp4(vsubq_f32(vld1q_f32(p + t), top)); sum = vaddq_f32(sum, e); vst1q_f32(p + t, e); }
        const float inv = 1 / vaddvq_f32(sum);
        for (int t = 0; t < T; ++t) p[t] *= inv;
        std::memset(y + r * stride, 0, d * sizeof(float));
    }
    for (int b = 0; b < T; b += B) for (int m = 0; m < rows; m += 4) {
        const int have = std::min(4, rows - m), end = std::min(b + B, T);
        const float *p = work + m * row;
        for (int i = 0; i < d; i += 16) {
            float *o[4];
            float32x4_t s[4][4];
            for (int r = 0; r < 4; ++r) o[r] = y + (m + std::min(r, have - 1)) * stride + i;
            auto a0 = vld1q_f32(o[0]), a1 = vld1q_f32(o[0] + 4), a2 = vld1q_f32(o[0] + 8), a3 = vld1q_f32(o[0] + 12);
            auto b0 = vld1q_f32(o[1]), b1 = vld1q_f32(o[1] + 4), b2 = vld1q_f32(o[1] + 8), b3 = vld1q_f32(o[1] + 12);
            auto c0 = vld1q_f32(o[2]), c1 = vld1q_f32(o[2] + 4), c2 = vld1q_f32(o[2] + 8), c3 = vld1q_f32(o[2] + 12);
            auto d0 = vld1q_f32(o[3]), d1 = vld1q_f32(o[3] + 4), d2 = vld1q_f32(o[3] + 8), d3 = vld1q_f32(o[3] + 12);
            for (int t = b; t < end; ++t) {
                const float *v = V + size_t(t) * d + i;
                const auto v0 = vld1q_f32(v), v1 = vld1q_f32(v + 4), v2 = vld1q_f32(v + 8), v3 = vld1q_f32(v + 12);
                auto w = vld1q_dup_f32(p + t);
                a0 = vfmaq_f32(a0, v0, w); a1 = vfmaq_f32(a1, v1, w); a2 = vfmaq_f32(a2, v2, w); a3 = vfmaq_f32(a3, v3, w);
                w = vld1q_dup_f32(p + row + t);
                b0 = vfmaq_f32(b0, v0, w); b1 = vfmaq_f32(b1, v1, w); b2 = vfmaq_f32(b2, v2, w); b3 = vfmaq_f32(b3, v3, w);
                w = vld1q_dup_f32(p + 2 * row + t);
                c0 = vfmaq_f32(c0, v0, w); c1 = vfmaq_f32(c1, v1, w); c2 = vfmaq_f32(c2, v2, w); c3 = vfmaq_f32(c3, v3, w);
                w = vld1q_dup_f32(p + 3 * row + t);
                d0 = vfmaq_f32(d0, v0, w); d1 = vfmaq_f32(d1, v1, w); d2 = vfmaq_f32(d2, v2, w); d3 = vfmaq_f32(d3, v3, w);
            }
            s[0][0] = a0; s[0][1] = a1; s[0][2] = a2; s[0][3] = a3; s[1][0] = b0; s[1][1] = b1; s[1][2] = b2; s[1][3] = b3;
            s[2][0] = c0; s[2][1] = c1; s[2][2] = c2; s[2][3] = c3; s[3][0] = d0; s[3][1] = d1; s[3][2] = d2; s[3][3] = d3;
            for (int r = 0; r < have; ++r) for (int j = 0; j < 4; ++j) vst1q_f32(y + (m + r) * stride + i + 4 * j, s[r][j]);
        }
    }
#else
    for (int r = 0; r < rows; ++r) {
        float *p = work + r * row, *out = y + r * stride, top = -1e30f, sum = 0;
        for (int t = 0; t < T; ++t) { p[t] = dot(q + size_t(r) * d, K + size_t(t) * d, d) * scale; top = std::max(top, p[t]); }
        for (int t = 0; t < T; ++t) sum += p[t] = std::exp(p[t] - top);
        std::fill(out, out + d, 0.f);
        for (int t = 0; t < T; ++t) for (int i = 0; i < d; ++i) out[i] += p[t] / sum * V[size_t(t) * d + i];
    }
#endif
}

// Una fila de la salida entera de un producto a F32:
//   y[n] = sb[n] * (sa * suma de C + suma de value[e] * w[e][n])
// c[p]: columna 0 de la fila en cada trozo de K; las celdas de 4 columnas están a col enteros.
inline void to_float(const int32_t *const *c, int parts, size_t col, float sa, const float *sb, const float *value,
                     const int8_t *const *w, int n, float *y, bool ahead = false) {
#if defined(__aarch64__)
    const auto v = vld1q_f32(value);
    const float top = vmaxvq_f32(vabsq_f32(v)), se = top > 0 ? top / 32767.f : 1.f;
    const auto coef = vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v, 1 / se)));
    for (int j = 0; j < n; j += 16) {
        const int32_t *from = c[0] + j / 4 * col;
        // Cada línea de caché tiene cuatro filas. Trae la que harán falta ocho filas después.
        if (ahead) for (int p = 0; p < parts; ++p) for (int i = 0; i < 4; ++i) __builtin_prefetch(c[p] + (j / 4 + i) * col + 32, 0, 3);
        auto s0 = vld1q_s32(from), s1 = vld1q_s32(from + col), s2 = vld1q_s32(from + 2 * col), s3 = vld1q_s32(from + 3 * col);
        for (int p = 1; p < parts; ++p) {
            from = c[p] + j / 4 * col;
            s0 = vaddq_s32(s0, vld1q_s32(from)); s1 = vaddq_s32(s1, vld1q_s32(from + col));
            s2 = vaddq_s32(s2, vld1q_s32(from + 2 * col)); s3 = vaddq_s32(s3, vld1q_s32(from + 3 * col));
        }
        auto b = vld1q_s8(w[0] + j);
        auto lo = vmovl_s8(vget_low_s8(b)), hi = vmovl_high_s8(b);
        auto x0 = vmull_lane_s16(vget_low_s16(lo), coef, 0), x1 = vmull_high_lane_s16(lo, coef, 0);
        auto x2 = vmull_lane_s16(vget_low_s16(hi), coef, 0), x3 = vmull_high_lane_s16(hi, coef, 0);
        auto mix = [&](int e, auto lane) {
            constexpr int L = decltype(lane)::value;
            b = vld1q_s8(w[e] + j);
            lo = vmovl_s8(vget_low_s8(b)); hi = vmovl_high_s8(b);
            x0 = vmlal_lane_s16(x0, vget_low_s16(lo), coef, L); x1 = vmlal_high_lane_s16(x1, lo, coef, L);
            x2 = vmlal_lane_s16(x2, vget_low_s16(hi), coef, L); x3 = vmlal_high_lane_s16(x3, hi, coef, L);
        };
        mix(1, std::integral_constant<int, 1>{}); mix(2, std::integral_constant<int, 2>{}); mix(3, std::integral_constant<int, 3>{});
        auto put = [&](int i, int32x4_t s, int32x4_t x) {
            vst1q_f32(y + j + i, vmulq_f32(vfmaq_n_f32(vmulq_n_f32(vcvtq_f32_s32(s), sa), vcvtq_f32_s32(x), se), vld1q_f32(sb + j + i)));
        };
        put(0, s0, x0); put(4, s1, x1); put(8, s2, x2); put(12, s3, x3);
    }
#else
    (void)ahead;
    for (int j = 0; j < n; ++j) {
        int32_t s = 0;
        for (int p = 0; p < parts; ++p) s += c[p][j / 4 * col + j % 4];
        float v = sa * s;
        for (int e = 0; e < kEdges; ++e) v += value[e] * w[e][j];
        y[j] = v * sb[j];
    }
#endif
}
// Sin valores apartados: y = C * sa * sb.
inline void to_float_plain(const int32_t *const *c, int parts, size_t col, float sa, const float *sb, int n, float *y, bool ahead) {
#if defined(__aarch64__)
    for (int j = 0; j < n; j += 16) for (int i = 0; i < 4; ++i) {
        const size_t at = size_t(j / 4 + i) * col;
        if (ahead) for (int p = 0; p < parts; ++p) __builtin_prefetch(c[p] + at + 32, 0, 3);
        auto s = vld1q_s32(c[0] + at);
        for (int p = 1; p < parts; ++p) s = vaddq_s32(s, vld1q_s32(c[p] + at));
        vst1q_f32(y + j + i * 4, vmulq_f32(vmulq_n_f32(vcvtq_f32_s32(s), sa), vld1q_f32(sb + j + i * 4)));
    }
#else
    (void)ahead;
    for (int j = 0; j < n; ++j) {
        int32_t s = 0;
        for (int p = 0; p < parts; ++p) s += c[p][j / 4 * col + j % 4];
        y[j] = sa * float(s) * sb[j];
    }
#endif
}
// y[n] += sb[n] * suma de value[e] * w[e][n], de cuatro en cuatro e. n múltiplo de 16.
inline void add_edges(const float *sb, const float *value, const int8_t *const *w, int edges, int n, float *y) {
#if defined(__aarch64__)
    int16x4_t coef[kMostEdges / 4];
    float top = 0;
    for (int e = 0; e < edges; ++e) top = std::max(top, std::fabs(value[e]));
    if (top == 0) return;
    const float se = top / 32767.f;
    for (int e = 0; e < edges; e += 4) coef[e / 4] = vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(value + e), 1 / se)));
    for (int j = 0; j < n; j += 16) {
        auto x0 = vdupq_n_f32(0), x1 = x0, x2 = x0, x3 = x0;
        for (int e = 0; e < edges; e += 4) {
            auto s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
            const auto mix = [&](int i, auto lane) {
                constexpr int L = decltype(lane)::value;
                const auto b = vld1q_s8(w[e + i] + j);
                const auto lo = vmovl_s8(vget_low_s8(b)), hi = vmovl_high_s8(b);
                s0 = vmlal_lane_s16(s0, vget_low_s16(lo), coef[e / 4], L); s1 = vmlal_high_lane_s16(s1, lo, coef[e / 4], L);
                s2 = vmlal_lane_s16(s2, vget_low_s16(hi), coef[e / 4], L); s3 = vmlal_high_lane_s16(s3, hi, coef[e / 4], L);
            };
            mix(0, std::integral_constant<int, 0>{}); mix(1, std::integral_constant<int, 1>{}); mix(2, std::integral_constant<int, 2>{}); mix(3, std::integral_constant<int, 3>{});
            x0 = vaddq_f32(x0, vcvtq_f32_s32(s0)); x1 = vaddq_f32(x1, vcvtq_f32_s32(s1)); x2 = vaddq_f32(x2, vcvtq_f32_s32(s2)); x3 = vaddq_f32(x3, vcvtq_f32_s32(s3));
        }
        const auto put = [&](int i, float32x4_t x) { vst1q_f32(y + j + i, vfmaq_f32(vld1q_f32(y + j + i), vmulq_n_f32(x, se), vld1q_f32(sb + j + i))); };
        put(0, x0); put(4, x1); put(8, x2); put(12, x3);
    }
#else
    for (int j = 0; j < n; ++j) { float v = 0; for (int e = 0; e < edges; ++e) v += value[e] * w[e][j]; y[j] += v * sb[j]; }
#endif
}
} // namespace edge::qwen35
