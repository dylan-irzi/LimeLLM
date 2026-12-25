// Conversiones entre ggml (Q4_0, F32) y los diseños nativos INT8 del RK3588.
// Sin dependencias de ggml ni de RKNN. Cada función trabaja sobre un rango
// para poder repartirla entre hilos. Hay ruta escalar para pruebas en PC.
//
//   A nativo  [K/16][M][16]    int8
//   B nativo  [N/32][K/32][32][32] int8
//   C nativo  [N/4][M][4]      int32
//
// Aproximación:  Y[m,n] = sa[m] * sb[n] * sum_k qa[m,k] * qb[n,k]
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace edge::npu {

constexpr int kA = 16, kB = 32, kC = 4;
constexpr int kQ4Block = 18;               // uint16 escala FP16 + 32 nibbles

// Posición de la fila m y columna k (múltiplo de la celda): k*col + m*row.
//   nativo: col = M, row = celda.   normal: col = 1, row = K o N.
struct Layout { size_t col, row; };

inline float half_to_float(uint16_t h) {
#if defined(__aarch64__)
    return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(h))), 0);
#else
    const uint32_t s = uint32_t(h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023;
    if (e == 0) return (s ? -1.f : 1.f) * std::ldexp(float(m), -24);
    const uint32_t bits = s | ((e == 31 ? 255 : e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
#endif
}

// Escala simétrica por fila de salida. La fila son K/32 bloques Q4_0.
inline float q4_row_scale(const uint8_t *row, int k) {
    float top = 0;
    for (int b = 0; b < k / 32; ++b, row += kQ4Block) {
        uint16_t h;
        std::memcpy(&h, row, 2);
        int peak = 0;
        for (int i = 2; i < kQ4Block; ++i)
            peak = std::max({peak, std::abs((row[i] & 15) - 8), std::abs((row[i] >> 4) - 8)});
        top = std::max(top, std::fabs(half_to_float(h)) * peak);
    }
    return top > 0 ? top / 127.f : 1.f;
}

// 32 filas consecutivas [n0, n0+32) y el tramo K [k0, k0+k). Un bloque Q4_0
// coincide con una celda de 32 valores del diseño nativo, así que basta una
// tabla de 16 entradas por bloque. No se materializa la matriz en FP32/FP16.
inline void pack_q4_group(const uint8_t *rows, size_t row_bytes, int k0, int k,
                          const float *scale, int8_t *dst) {
    for (int n = 0; n < kB; ++n) {
        const uint8_t *src = rows + n * row_bytes + size_t(k0 / 32) * kQ4Block;
        const float inv = 1.f / scale[n];
        for (int b = 0; b < k / 32; ++b, src += kQ4Block) {
            uint16_t h;
            std::memcpy(&h, src, 2);
            const float r = half_to_float(h) * inv;
            int8_t lut[16];
            for (int i = 0; i < 16; ++i)
                lut[i] = int8_t(std::clamp(int(std::lrintf((i - 8) * r)), -127, 127));
            int8_t *out = dst + size_t(b) * kB * 32 + n * 32;
#if defined(__aarch64__)
            const auto t = vld1q_s8(lut);
            const auto q = vld1q_u8(src + 2);
            vst1q_s8(out, vqtbl1q_s8(t, vandq_u8(q, vdupq_n_u8(15))));
            vst1q_s8(out + 16, vqtbl1q_s8(t, vshrq_n_u8(q, 4)));
#else
            for (int i = 0; i < 16; ++i) {
                out[i] = lut[src[2 + i] & 15];
                out[i + 16] = lut[src[2 + i] >> 4];
            }
#endif
        }
    }
}

inline float peak(const float *x, int k) {
#if defined(__aarch64__)
    auto a = vdupq_n_f32(0), b = a, c = a, d = a;
    for (int i = 0; i < k; i += 16) {
        a = vmaxq_f32(a, vabsq_f32(vld1q_f32(x + i)));
        b = vmaxq_f32(b, vabsq_f32(vld1q_f32(x + i + 4)));
        c = vmaxq_f32(c, vabsq_f32(vld1q_f32(x + i + 8)));
        d = vmaxq_f32(d, vabsq_f32(vld1q_f32(x + i + 12)));
    }
    return vmaxvq_f32(vmaxq_f32(vmaxq_f32(a, b), vmaxq_f32(c, d)));
#else
    float t = 0;
    for (int i = 0; i < k; ++i) t = std::max(t, std::fabs(x[i]));
    return t;
#endif
}

// Escala simétrica por token.
inline void scale_a(const float *x, size_t stride, int m0, int m1, int K, float *scale) {
    for (int m = m0; m < m1; ++m) {
        const float p = peak(x + m * stride, K);
        scale[m] = p > 0 ? p / 127.f : 1.f;
    }
}

// Filas [m0,m1) de una matriz M x K en F32 a A nativo con escalas ya calculadas.
// m0 debe ser múltiplo de 4: en el diseño nativo 4 filas x 16 bytes llenan una línea de caché.
// Con fine > 0 escribe además el residuo x/s - q, escalado por 254, en la fila
// m + fine. Dos pasadas INT8 equivalen a unos 16 bits de activación.
inline void quant_a(const float *x, size_t stride, int m0, int m1, Layout to, int K,
                    int8_t *dst, const float *scale, int fine = 0) {
    for (int m = m0; m < m1; m += 4) {
        const int rows = std::min(4, m1 - m);
        float inv[4];
        for (int r = 0; r < rows; ++r) inv[r] = 1.f / scale[m + r];
        for (int k = 0; k < K; k += kA) {
            int8_t *out = dst + k * to.col + m * to.row;
            int8_t *low = out + fine * to.row;
            for (int r = 0; r < rows; ++r) {
                const float *s = x + (m + r) * stride + k;
#if defined(__aarch64__)
                const auto v = vdupq_n_f32(inv[r]);
                float32x4_t f[4];
                int32x4_t q[4];
                for (int i = 0; i < 4; ++i) {
                    f[i] = vmulq_f32(vld1q_f32(s + 4 * i), v);
                    q[i] = vcvtnq_s32_f32(f[i]);
                }
                auto put = [&](int8_t *to) {
                    vst1q_s8(to, vcombine_s8(
                        vqmovn_s16(vcombine_s16(vqmovn_s32(q[0]), vqmovn_s32(q[1]))),
                        vqmovn_s16(vcombine_s16(vqmovn_s32(q[2]), vqmovn_s32(q[3])))));
                };
                put(out + r * to.row);
                if (fine) {
                    for (int i = 0; i < 4; ++i)
                        q[i] = vcvtnq_s32_f32(vmulq_n_f32(vsubq_f32(f[i], vcvtq_f32_s32(q[i])), 254.f));
                    put(low + r * to.row);
                }
#else
                for (int i = 0; i < kA; ++i) {
                    const float f = s[i] * inv[r];
                    const int q = std::clamp(int(std::lrintf(f)), -127, 127);
                    out[r * to.row + i] = int8_t(q);
                    if (fine) low[r * to.row + i] = int8_t(std::clamp(int(std::lrintf((f - q) * 254.f)), -127, 127));
                }
#endif
            }
        }
    }
}

// C nativo a F32. add acumula para la división por K. sb contiene N escalas.
inline void dequant_c(const int32_t *src, int m0, int m1, Layout from, int N,
                      const float *sa, const float *sb, float *y, size_t stride, bool add, int fine = 0) {
    for (int m = m0; m < m1; m += 4) {
        const int rows = std::min(4, m1 - m);
        for (int n = 0; n < N; n += kC) {
            const int32_t *in = src + n * from.col + m * from.row, *low = in + fine * from.row;
            for (int r = 0; r < rows; ++r) {
                float *out = y + (m + r) * stride + n;
#if defined(__aarch64__)
                auto c = vcvtq_f32_s32(vld1q_s32(in + r * from.row));
                if (fine) c = vfmaq_n_f32(c, vcvtq_f32_s32(vld1q_s32(low + r * from.row)), 1.f / 254);
                auto v = vmulq_f32(c, vmulq_n_f32(vld1q_f32(sb + n), sa[m + r]));
                vst1q_f32(out, add ? vaddq_f32(v, vld1q_f32(out)) : v);
#else
                for (int i = 0; i < kC; ++i) {
                    const float c = float(in[r * from.row + i]) + (fine ? float(low[r * from.row + i]) / 254 : 0.f);
                    const float v = c * (sb[n + i] * sa[m + r]);
                    out[i] = add ? out[i] + v : v;
                }
#endif
            }
        }
    }
}

// tanh para los 262144 logits. ggml lo calcula con tanhf en un solo hilo.
// 1 - 2/(exp(2|x|)+1) con reducción ln2 y polinomio de grado 6. Error < 3e-7.
inline void tanh_f32(const float *x, float *y, size_t n) {
    size_t i = 0;
#if defined(__aarch64__)
    const auto one = vdupq_n_f32(1), top = vdupq_n_f32(9.02f);
    for (; i + 4 <= n; i += 4) {
        const auto v = vld1q_f32(x + i);
        const auto a = vmulq_n_f32(vminq_f32(vabsq_f32(v), top), 2.f);
        const auto k = vrndnq_f32(vmulq_n_f32(a, 1.44269504f));
        const auto r = vfmsq_n_f32(vfmsq_n_f32(a, k, 0.693145752f), k, 1.42860677e-6f);
        auto p = vdupq_n_f32(1.f / 720);
        for (float c : {1.f / 120, 1.f / 24, 1.f / 6, .5f, 1.f, 1.f}) p = vfmaq_f32(vdupq_n_f32(c), p, r);
        const auto e = vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(vcvtq_s32_f32(k), 23)));
        const auto t = vdivq_f32(vsubq_f32(e, one), vaddq_f32(e, one));
        vst1q_f32(y + i, vbslq_f32(vdupq_n_u32(0x80000000u), v, t));
    }
#endif
    for (; i < n; ++i) y[i] = std::tanh(x[i]);
}

// 32 filas F32 a B nativo. Para pesos que no son Q4_0 (PLE en BF16, Q4_K y Q6_K).
inline void pack_f32_group(const float *rows, size_t stride, int k0, int k,
                           const float *scale, int8_t *dst) {
    for (int n = 0; n < kB; ++n) {
        const float *src = rows + n * stride + k0, inv = 1.f / scale[n];
#if defined(__aarch64__)
        for (int i = 0; i < k; i += 16) {
            int32x4_t q[4];
            for (int j = 0; j < 4; ++j) q[j] = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(src + i + 4 * j), inv));
            vst1q_s8(dst + size_t(i / 32) * kB * 32 + n * 32 + i % 32, vcombine_s8(
                vqmovn_s16(vcombine_s16(vqmovn_s32(q[0]), vqmovn_s32(q[1]))),
                vqmovn_s16(vcombine_s16(vqmovn_s32(q[2]), vqmovn_s32(q[3])))));
        }
        continue;
#endif
        for (int i = 0; i < k; ++i)
            dst[size_t(i / 32) * kB * 32 + n * 32 + i % 32] =
                int8_t(std::clamp(int(std::lrintf(src[i] * inv)), -127, 127));
    }
}

// Y = X * W^T con W en BF16 y X en F32. ggml no tiene ruta NEON para BF16 sin
// la extensión bf16 de ARMv8.6 (ausente en A76/A55) y usa un bucle escalar.
// n0 y n1 delimitan filas de W, múltiplos de 4.
inline float bf16(uint16_t h) {
    const uint32_t b = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
inline void mul_bf16(const uint16_t *w, int K, int n0, int n1, const float *x, int M,
                     float *y, size_t ystride) {
    for (int n = n0; n < n1; n += 4) {
        const uint16_t *W[4];
        for (int j = 0; j < 4; ++j) W[j] = w + size_t(n + std::min(j, n1 - 1 - n)) * K;
        const int cols = std::min(4, n1 - n);
        for (int m = 0; m < M; m += 4) {
            const int rows = std::min(4, M - m);
#if defined(__aarch64__)
            float32x4_t acc[4][4];
            for (auto &r : acc) for (auto &v : r) v = vdupq_n_f32(0);
            const float *X[4];
            for (int r = 0; r < rows; ++r) X[r] = x + size_t(m + r) * K;
            auto load = [](const uint16_t *p) {
                return vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(p), 16));
            };
            auto body = [&](auto R) {
                for (int k = 0; k < K; k += 4) {
                    const auto a = load(W[0] + k), b = load(W[1] + k), c = load(W[2] + k), d = load(W[3] + k);
                    for (int r = 0; r < decltype(R)::value; ++r) {
                        const auto v = vld1q_f32(X[r] + k);
                        acc[r][0] = vfmaq_f32(acc[r][0], v, a);
                        acc[r][1] = vfmaq_f32(acc[r][1], v, b);
                        acc[r][2] = vfmaq_f32(acc[r][2], v, c);
                        acc[r][3] = vfmaq_f32(acc[r][3], v, d);
                    }
                }
            };
            switch (rows) {
            case 4: body(std::integral_constant<int, 4>{}); break;
            case 3: body(std::integral_constant<int, 3>{}); break;
            case 2: body(std::integral_constant<int, 2>{}); break;
            default: body(std::integral_constant<int, 1>{});
            }
            for (int r = 0; r < rows; ++r) for (int j = 0; j < cols; ++j)
                y[size_t(m + r) * ystride + n + j] = vaddvq_f32(acc[r][j]);
#else
            for (int r = 0; r < rows; ++r) for (int j = 0; j < cols; ++j) {
                float lanes[8]{};
                const float *s = x + size_t(m + r) * K;
                for (int k = 0; k < K; k += 8)
                    for (int i = 0; i < 8; ++i) lanes[i] += s[k + i] * bf16(W[j][k + i]);
                float t = 0;
                for (float v : lanes) t += v;
                y[size_t(m + r) * ystride + n + j] = t;
            }
#endif
        }
    }
}
} // namespace edge::npu
