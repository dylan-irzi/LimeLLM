// Atención con KV Q8_0 por bloques. Mismo resultado que ggml salvo redondeo.
//
// ggml recorre cada par (consulta, clave) por separado y descuantiza la fila V
// en cada par. En Gemma 4 E2B las 8 cabezas comparten una sola KV, así que cada
// fila se descuantiza 8 x M veces. Aquí se descuantiza una vez por tesela y se
// procesan cuatro consultas a la vez. La memoria auxiliar no depende del contexto.
#pragma once
#include "kernels.hpp"
#include <limits>
#include <vector>

namespace edge::npu {
struct Q8Block { uint16_t d; int8_t q[32]; };
static_assert(sizeof(Q8Block) == 34, "Q8_0");

struct AttnJob {
    const float *const *q;          // nq filas de dk
    const uint16_t *const *mask;    // nq filas FP16 de nkv, o nullptr
    float *const *out;              // nq filas de dv
    int nq, dk, dv;
    int64_t nkv;
    const uint8_t *k, *v;
    size_t k_stride, v_stride;
    float scale;
    // Tramo de claves. Con top y sum, out queda sin normalizar para unir tramos.
    int64_t from = 0, to = -1;
    float *top = nullptr, *sum = nullptr;
};

#if defined(__aarch64__)
// exp(x) para x <= 0. Por debajo de -87 devuelve 0.
inline float32x4_t exp_neg(float32x4_t x) {
    const auto low = vdupq_n_f32(-87.f);
    const auto keep = vcgeq_f32(x, low);
    x = vmaxq_f32(x, low);
    const auto k = vrndnq_f32(vmulq_n_f32(x, 1.44269504f));
    const auto r = vfmsq_n_f32(vfmsq_n_f32(x, k, 0.693145752f), k, 1.42860677e-6f);
    auto p = vdupq_n_f32(1.f / 720);
    for (float c : {1.f / 120, 1.f / 24, 1.f / 6, .5f, 1.f, 1.f}) p = vfmaq_f32(vdupq_n_f32(c), p, r);
    const auto e = vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(vcvtq_s32_f32(k), 23));
    return vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_s32(e), keep));
}
#endif

// Peso relativo por debajo del cual una clave no suma V. Con 131072 claves el
// error relativo no pasa de 4e-5, muy inferior al de la KV en Q8_0.
constexpr float kSkip = 3e-10f;

inline void attention_q8(const AttnJob &j) {
    constexpr int T = 64, Q = 64, G = 4, P = 16;
    constexpr float inf = std::numeric_limits<float>::infinity();
    const int kb = j.dk / 32, vb = j.dv / 32;
    const int64_t end = j.to < 0 ? j.nkv : j.to;
    thread_local std::vector<int8_t> qi;
    thread_local std::vector<float> dq, v, acc, kd;
    kd.resize(size_t(T) * kb);
    qi.resize(size_t(Q) * j.dk);
    dq.resize(size_t(Q) * kb);
    v.resize(size_t(T) * j.dv);
    acc.resize(size_t(Q) * j.dv);
    alignas(64) float mk[T * G], w[T * G];
    for (int q0 = 0; q0 < j.nq; q0 += Q) {
        const int nq = std::min(Q, j.nq - q0), groups = (nq + G - 1) / G;
        float top[Q], sum[Q] = {};
        std::fill(top, top + Q, -inf);
        std::fill(acc.begin(), acc.end(), 0.f);
        std::fill(qi.begin(), qi.end(), int8_t(0));
        std::fill(dq.begin(), dq.end(), 0.f);
        // qi: [grupo][bloque][4 consultas][32]; dq: [grupo][bloque][4]
        for (int i = 0; i < nq; ++i) for (int b = 0; b < kb; ++b) {
            const float *x = j.q[q0 + i] + b * 32;
            const float d = peak(x, 32) / 127, id = d ? 1 / d : 0;
            const size_t at = size_t(i / G) * kb + b;
            dq[at * G + i % G] = d;
            for (int e = 0; e < 32; ++e) qi[(at * G + i % G) * 32 + e] = int8_t(std::nearbyint(x[e] * id));
        }
        for (int64_t t = j.from; t < end; t += T) {
            const int nk = int(std::min<int64_t>(T, end - t));
            bool ready = false;
            uint64_t done = 0;      // filas V de la tesela ya descuantizadas
            for (int g = 0; g < groups; ++g) {
                bool any = false;
                for (int i = 0; i < G; ++i) {
                    const int row = g * G + i;
                    if (row >= nq) { for (int k = 0; k < nk; ++k) mk[k * G + i] = -inf; continue; }
                    if (!j.mask) { any = true; for (int k = 0; k < nk; ++k) mk[k * G + i] = 0; continue; }
                    const uint16_t *m = j.mask[q0 + row] + t;
                    for (int k = 0; k < nk; ++k) {
                        if (m[k] == 0xFC00) mk[k * G + i] = -inf;
                        else { mk[k * G + i] = m[k] ? half_to_float(m[k]) : 0.f; any = true; }
                    }
                }
                if (!any) continue;
                if (!ready) {
                    ready = true;
                    for (int k = 0; k < nk; ++k) {
                        const auto *r = reinterpret_cast<const Q8Block *>(j.k + (t + k) * j.k_stride);
                        for (int b = 0; b < kb; ++b) kd[size_t(k) * kb + b] = half_to_float(r[b].d);
                    }
                }
                // V: [panel de 16 columnas][clave][16]. Solo las filas que alguna consulta usa.
                auto values = [&](uint64_t use) {
                    for (uint64_t left = use & ~done; left; left &= left - 1) {
                        const int k = __builtin_ctzll(left);
                        const auto *r = reinterpret_cast<const Q8Block *>(j.v + (t + k) * j.v_stride);
                        for (int b = 0; b < vb; ++b) {
                            const float d = half_to_float(r[b].d);
                            for (int h = 0; h < 2; ++h) {
                                float *o = &v[(size_t(b) * 2 + h) * T * P + k * P];
                                const int8_t *s = r[b].q + h * P;
#if defined(__aarch64__)
                                const auto x = vld1q_s8(s);
                                const auto lo = vmovl_s8(vget_low_s8(x)), hi = vmovl_s8(vget_high_s8(x));
                                vst1q_f32(o, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), d));
                                vst1q_f32(o + 4, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), d));
                                vst1q_f32(o + 8, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), d));
                                vst1q_f32(o + 12, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), d));
#else
                                for (int e = 0; e < P; ++e) o[e] = s[e] * d;
#endif
                            }
                        }
                    }
                    done |= use;
                };
                const int8_t *qg = &qi[size_t(g) * kb * G * 32];
                const float *dg = &dq[size_t(g) * kb * G];
                float *ag = &acc[size_t(g) * G * j.dv];
                float *tg = top + g * G, *sg = sum + g * G;
#if defined(__aarch64__)
                auto best = vdupq_n_f32(-inf);
                for (int k = 0; k < nk; ++k) {
                    const auto *r = reinterpret_cast<const Q8Block *>(j.k + (t + k) * j.k_stride);
                    auto s = vdupq_n_f32(0);
                    for (int b = 0; b < kb; ++b) {
                        const auto k0 = vld1q_s8(r[b].q), k1 = vld1q_s8(r[b].q + 16);
                        const int8_t *a = qg + b * G * 32;
                        int32x4_t d[G];
                        for (int i = 0; i < G; ++i)
                            d[i] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), k0, vld1q_s8(a + i * 32)), k1, vld1q_s8(a + i * 32 + 16));
                        const auto z = vpaddq_s32(vpaddq_s32(d[0], d[1]), vpaddq_s32(d[2], d[3]));
                        s = vfmaq_f32(s, vcvtq_f32_s32(z), vmulq_n_f32(vld1q_f32(dg + b * G), kd[size_t(k) * kb + b]));
                    }
                    s = vaddq_f32(vmulq_n_f32(s, j.scale), vld1q_f32(mk + k * G));
                    best = vmaxq_f32(best, s);
                    vst1q_f32(w + k * G, s);
                }
                const auto old = vld1q_f32(tg), now = vmaxq_f32(old, best);
                // Sin claves visibles aún: evita inf - inf.
                const auto base = vbslq_f32(vceqq_f32(now, vdupq_n_f32(-inf)), vdupq_n_f32(0), now);
                const auto shrink = exp_neg(vsubq_f32(old, base));
                auto total = vmulq_f32(vld1q_f32(sg), shrink);
                uint64_t use = 0;
                int list[T], count = 0;
                for (int k = 0; k < nk; ++k) {
                    const auto e = exp_neg(vsubq_f32(vld1q_f32(w + k * G), base));
                    total = vaddq_f32(total, e);
                    vst1q_f32(w + k * G, e);
                    if (vmaxvq_f32(e) > kSkip) { use |= uint64_t(1) << k; list[count++] = k; }
                }
                vst1q_f32(tg, now);
                vst1q_f32(sg, total);
                if (!count) continue;   // el máximo no cambia, así que shrink es 1
                values(use);
                for (int c = 0; c < j.dv / P; ++c) {    // acc: [panel][4 consultas][16]
                    float *o = ag + c * G * P;
                    const float *x = &v[size_t(c) * T * P];
                    float32x4_t y[G][4];
                    for (int i = 0; i < 4; ++i) {
                        y[0][i] = vmulq_laneq_f32(vld1q_f32(o + i * 4), shrink, 0);
                        y[1][i] = vmulq_laneq_f32(vld1q_f32(o + P + i * 4), shrink, 1);
                        y[2][i] = vmulq_laneq_f32(vld1q_f32(o + 2 * P + i * 4), shrink, 2);
                        y[3][i] = vmulq_laneq_f32(vld1q_f32(o + 3 * P + i * 4), shrink, 3);
                    }
                    for (int n = 0; n < count; ++n) {
                        const int k = list[n];
                        const auto e = vld1q_f32(w + k * G);
                        for (int i = 0; i < 4; ++i) {
                            const auto z = vld1q_f32(x + k * P + i * 4);
                            y[0][i] = vfmaq_laneq_f32(y[0][i], z, e, 0);
                            y[1][i] = vfmaq_laneq_f32(y[1][i], z, e, 1);
                            y[2][i] = vfmaq_laneq_f32(y[2][i], z, e, 2);
                            y[3][i] = vfmaq_laneq_f32(y[3][i], z, e, 3);
                        }
                    }
                    for (int r = 0; r < G; ++r) for (int i = 0; i < 4; ++i) vst1q_f32(o + r * P + i * 4, y[r][i]);
                }
#else
                values(nk == 64 ? ~uint64_t(0) : (uint64_t(1) << nk) - 1);
                for (int i = 0; i < G; ++i) {
                    float best = tg[i];
                    for (int k = 0; k < nk; ++k) {
                        const auto *r = reinterpret_cast<const Q8Block *>(j.k + (t + k) * j.k_stride);
                        float s = 0;
                        for (int b = 0; b < kb; ++b) {
                            int32_t d = 0;
                            for (int e = 0; e < 32; ++e) d += int(r[b].q[e]) * qg[(b * G + i) * 32 + e];
                            s += d * dg[b * G + i] * kd[size_t(k) * kb + b];
                        }
                        w[k * G + i] = s * j.scale + mk[k * G + i];
                        best = std::max(best, w[k * G + i]);
                    }
                    if (best == -inf) continue;
                    const float shrink = std::exp(tg[i] - best);
                    tg[i] = best;
                    sg[i] *= shrink;
                    for (int c = 0; c < j.dv; ++c) ag[c / P * G * P + i * P + c % P] *= shrink;
                    for (int k = 0; k < nk; ++k) {
                        const float e = std::exp(w[k * G + i] - best);
                        sg[i] += e;
                        for (int c = 0; c < j.dv; ++c)
                            ag[c / P * G * P + i * P + c % P] += e * v[size_t(c / P) * T * P + k * P + c % P];
                    }
                }
#endif
            }
        }
        for (int i = 0; i < nq; ++i) {
            const float n = j.top ? 1 : sum[i] ? 1 / sum[i] : 0;
            if (j.top) { j.top[q0 + i] = top[i]; j.sum[q0 + i] = sum[i]; }
            const float *a = &acc[size_t(i / G) * G * j.dv];
            for (int c = 0; c < j.dv; ++c) j.out[q0 + i][c] = a[c / P * G * P + (i % G) * P + c % P] * n;
        }
    }
}

// Une a (top, sum, acc) el resultado parcial de otro tramo de claves.
inline void attention_join(float &top, float &sum, float *acc, float t, float s, const float *y, int dv) {
    if (!(s > 0)) return;
    // Un solo producto por suma: con dos, el compilador elige cuál fusionar y el redondeo cambia según el sitio.
    if (t > top) {
        const float old = std::exp(top - t);
        top = t;
        sum = sum * old + s;
        for (int c = 0; c < dv; ++c) acc[c] = acc[c] * old + y[c];
    } else {
        const float now = std::exp(t - top);
        sum += s * now;
        for (int c = 0; c < dv; ++c) acc[c] += y[c] * now;
    }
}

// Fila Q8_0 a INT8 con una sola escala. Devuelve la escala.
inline float requant_q8(const Q8Block *b, int blocks, int8_t *out) {
    float top = 0;
    for (int i = 0; i < blocks; ++i) {
        int peak = 0;
        for (int e = 0; e < 32; ++e) peak = std::max(peak, std::abs(int(b[i].q[e])));
        top = std::max(top, std::fabs(half_to_float(b[i].d)) * peak);
    }
    if (!(top > 0)) { std::memset(out, 0, size_t(blocks) * 32); return 1; }
    const float scale = top / 127;
    for (int i = 0; i < blocks; ++i) {
        const float f = half_to_float(b[i].d) / scale;
        for (int e = 0; e < 32; ++e) out[i * 32 + e] = int8_t(std::nearbyint(b[i].q[e] * f));
    }
    return scale;
}

#if defined(__aarch64__)
// Redondeo de |x| < 512 al entero más próximo con una suma. En el A76 las conversiones
// FP16 (FRINT, FCVT, SCVTF) admiten una por cada 4 ciclos y dominaban el softmax.
struct Rounded { float16x8_t f; int16x8_t i; };
inline Rounded round16(float16x8_t x) {
    const auto magic = vdupq_n_f16(1536), t = vaddq_f16(x, magic);
    return {vsubq_f16(t, magic), vsubq_s16(vreinterpretq_s16_f16(t), vreinterpretq_s16_f16(magic))};
}
// exp(x) para x <= 0 en FP16. Por debajo de -17 da 0 en la práctica.
inline float16x8_t exp16_neg(float16x8_t x) {
    x = vmaxq_f16(x, vdupq_n_f16(-20));
    const auto [k, n] = round16(vmulq_n_f16(x, float16_t(1.44269504)));
    // La reducción en base e evita el redondeo de y: ln2 = 0,693359375 - 2,12e-4.
    const auto r = vfmaq_n_f16(vfmsq_n_f16(x, k, float16_t(.693359375)), k, float16_t(2.12194e-4));
    auto p = vfmaq_n_f16(vdupq_n_f16(float16_t(1. / 6)), r, float16_t(1. / 24));
    p = vfmaq_f16(vdupq_n_f16(.5), p, r);
    p = vfmaq_f16(vdupq_n_f16(1), p, r);
    p = vfmaq_f16(vdupq_n_f16(1), p, r);
    // 2^k en dos factores: k llega a -29 y el exponente FP16 normal solo a -14.
    const auto half = vshrq_n_s16(n, 1), one = vdupq_n_s16(15);
    return vmulq_f16(vmulq_f16(p, vreinterpretq_f16_s16(vshlq_n_s16(vaddq_s16(half, one), 10))),
                     vreinterpretq_f16_s16(vshlq_n_s16(vaddq_s16(vsubq_s16(n, half), one), 10)));
}
#endif

// Softmax de una tesela para la NPU. C nativo [T/4][M][4] INT32 con puntuaciones,
// A nativo [T/16][2M][16] INT8 con pesos (T múltiplo de 32): valor en la fila r y residuo/254 en M + r.
// Cada peso incluye la escala de su valor: a[k] = exp(s[k]-top) * gain[k] * 127.
struct SoftmaxTile {
    const int32_t *c;
    int8_t *a;
    int M, T, rows, keys;           // keys: claves existentes en la tesela
    const float *sq, *sk, *gain;    // sq ya incluye la escala de atención. gain <= 1
    const uint16_t *const *mask;    // por fila, FP16 desde la primera clave, o nullptr
    float *top, *sum;
};
inline void softmax_tile(const SoftmaxTile &j) {
    constexpr float inf = std::numeric_limits<float>::infinity();
    // En el diseño nativo las celdas de una fila distan una potencia de dos y caen en los
    // mismos conjuntos de caché. Por bloques de B filas la lectura y escritura son continuas.
    constexpr int B = 64;
    const size_t row = j.T + 16;
    thread_local std::vector<float> buffer;
    thread_local std::vector<int8_t> bytes;
    buffer.resize(row * B);
    bytes.resize(row * B * 2);
    const int used = (j.keys + 3) / 4 * 4;
#if defined(__aarch64__)
    thread_local std::vector<float16_t> scaled;     // gain x 127
    scaled.resize(j.T);
    for (int k = 0; k < j.T; k += 4) vst1_f16(&scaled[k], vcvt_f16_f32(vmulq_n_f32(vld1q_f32(j.gain + k), 127.f)));
    const float16_t *gain = scaled.data();
#endif
    for (int r0 = 0; r0 < j.rows; r0 += B) {
        const int rows = std::min(B, j.rows - r0);
        for (int n = 0; n < used; n += 4) {
            const int32_t *c = j.c + size_t(n) * j.M + size_t(r0) * 4;
            float *s = &buffer[n];
#if defined(__aarch64__)
            const auto k = vld1q_f32(j.sk + n);
            for (int r = 0; r < rows; ++r)
                vst1q_f32(s + r * row, vmulq_n_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(c + r * 4)), k), j.sq[r0 + r]));
#else
            for (int r = 0; r < rows; ++r) for (int i = 0; i < 4; ++i) s[r * row + i] = float(c[r * 4 + i]) * j.sk[n + i] * j.sq[r0 + r];
#endif
        }
        for (int r = 0; r < rows; ++r) {
            float *x = &buffer[r * row];
            std::fill(x + j.keys, x + j.T, -inf);
            if (j.mask) if (const uint16_t *m = j.mask[r0 + r])
                for (int k = 0; k < j.keys; ++k) if (m[k]) x[k] += m[k] == 0xFC00 ? -inf : half_to_float(m[k]);
            int8_t *hi = &bytes[r * row], *lo = hi + row * B;
#if defined(__aarch64__)
            auto best = vdupq_n_f32(-inf);
            for (int k = 0; k < j.T; k += 4) best = vmaxq_f32(best, vld1q_f32(x + k));
            const float top = vmaxvq_f32(best);
            const auto base = vdupq_n_f32(top == -inf ? 0 : top);
            auto total = vdupq_n_f32(0);
            // FP16: 8 pesos por instrucción. Error relativo ~1e-3, por debajo del de K en INT8.
            for (int k = 0; k < j.T; k += 32) {
                auto part = vdupq_n_f16(0);
                int16x8_t q[4], f[4];
                for (int i = 0; i < 4; ++i) {
                    const float *at = x + k + i * 8;
                    const auto e = exp16_neg(vcvt_high_f16_f32(vcvt_f16_f32(vsubq_f32(vld1q_f32(at), base)), vsubq_f32(vld1q_f32(at + 4), base)));
                    part = vaddq_f16(part, e);
                    const auto v = vmulq_f16(e, vld1q_f16(gain + k + i * 8));
                    const auto whole = round16(v);
                    q[i] = whole.i;
                    f[i] = round16(vmulq_n_f16(vsubq_f16(v, whole.f), 254)).i;
                }
                total = vaddq_f32(total, vaddq_f32(vcvt_f32_f16(vget_low_f16(part)), vcvt_high_f32_f16(part)));
                for (int i = 0; i < 2; ++i) {
                    vst1q_s8(hi + k + i * 16, vcombine_s8(vmovn_s16(q[i * 2]), vmovn_s16(q[i * 2 + 1])));
                    vst1q_s8(lo + k + i * 16, vcombine_s8(vqmovn_s16(f[i * 2]), vqmovn_s16(f[i * 2 + 1])));
                }
            }
            j.sum[r0 + r] = vaddvq_f32(total);
#else
            float top = -inf, total = 0;
            for (int k = 0; k < j.T; ++k) top = std::max(top, x[k]);
            for (int k = 0; k < j.T; ++k) {
                const float e = x[k] == -inf ? 0 : std::exp(x[k] - top), v = e * j.gain[k] * 127;
                const int q = int(std::nearbyint(v));
                total += e;
                hi[k] = int8_t(q);
                lo[k] = int8_t(std::clamp(int(std::nearbyint((v - q) * 254)), -127, 127));
            }
            j.sum[r0 + r] = total;
#endif
            j.top[r0 + r] = top;
        }
        for (int k = 0; k < j.T; k += 16) for (int fine = 0; fine < 2; ++fine) {
            int8_t *to = j.a + size_t(k) * 2 * j.M + size_t(r0 + (fine ? j.M : 0)) * 16;
            const int8_t *from = &bytes[(fine ? row * B : 0) + k];
            for (int r = 0; r < rows; ++r) std::memcpy(to + r * 16, from + r * row, 16);
        }
    }
}

// Filas [r0, r0+rows) de Y nativo [d/4][2M][4], en dos pasadas, a F32 contiguo.
inline void dequant_y(const int32_t *c, int M, int r0, int rows, int d, float unit, float *y) {
    for (int n = 0; n < d; n += 4) {
        const int32_t *hi = c + size_t(n) * 2 * M + r0 * 4, *lo = hi + M * 4;
        for (int r = 0; r < rows; ++r) {
            float *o = y + size_t(r) * d + n;
#if defined(__aarch64__)
            vst1q_f32(o, vmulq_n_f32(vfmaq_n_f32(vcvtq_f32_s32(vld1q_s32(hi + r * 4)), vcvtq_f32_s32(vld1q_s32(lo + r * 4)), 1.f / 254), unit));
#else
            for (int i = 0; i < 4; ++i) o[i] = (hi[r * 4 + i] + lo[r * 4 + i] / 254.f) * unit;
#endif
        }
    }
}
} // namespace edge::npu
