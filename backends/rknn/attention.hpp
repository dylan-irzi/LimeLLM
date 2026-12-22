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

inline void attention_q8(const AttnJob &j) {
    constexpr int T = 64, Q = 64, G = 4, P = 16;
    constexpr float inf = std::numeric_limits<float>::infinity();
    const int kb = j.dk / 32, vb = j.dv / 32;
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
        for (int64_t t = 0; t < j.nkv; t += T) {
            const int nk = int(std::min<int64_t>(T, j.nkv - t));
            bool ready = false;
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
                if (!ready) {   // V: [panel de 16 columnas][clave][16]
                    ready = true;
                    for (int k = 0; k < nk; ++k) {
                        const auto *r = reinterpret_cast<const Q8Block *>(j.k + (t + k) * j.k_stride);
                        for (int b = 0; b < kb; ++b) kd[size_t(k) * kb + b] = half_to_float(r[b].d);
                    }
                    for (int k = 0; k < nk; ++k) {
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
                }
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
                for (int k = 0; k < nk; ++k) {
                    const auto e = exp_neg(vsubq_f32(vld1q_f32(w + k * G), base));
                    total = vaddq_f32(total, e);
                    vst1q_f32(w + k * G, e);
                }
                vst1q_f32(tg, now);
                vst1q_f32(sg, total);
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
                    for (int k = 0; k < nk; ++k) {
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
            const float n = sum[i] ? 1 / sum[i] : 0;
            const float *a = &acc[size_t(i / G) * G * j.dv];
            for (int c = 0; c < j.dv; ++c) j.out[q0 + i][c] = a[c / P * G * P + (i % G) * P + c % P] * n;
        }
    }
}
} // namespace edge::npu
