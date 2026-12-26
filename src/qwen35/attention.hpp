// Atención de todos con todos en 8 bits, para el codificador de imágenes.
//
// Con miles de parches, casi todo el tiempo se va en dos productos: filas por claves y pesos por
// valores. Aquí ambos son INT8 y usan SDOT, cuatro veces más ancha que F32. Las claves y los
// valores van por grupos de 64 u 80, los de una tesela, y cada grupo comparte escala: así las
// puntuaciones se comparan y se elevan sin pasarlas una a una a F32.
//
//   K [clave/4][d/4][4 claves][4 valores]    V por grupo: [d/16][clave/4][16 valores][4 claves]
//
// La softmax avanza grupo a grupo, que cabe en L1, con el máximo visto hasta entonces. Si aparece
// uno mayor, lo acumulado se reduce en proporción.
#pragma once
#include "dots.hpp"
#include "matrices.hpp"

namespace edge::qwen35 {
struct Group { int at, have, room; };               // claves desde at, y sitio que ocupan: 64 u 80
constexpr int kGroup = 80;

// Filas de d valores (múltiplo de 16) a INT8 con la misma escala, que devuelve.
inline float to_int8(const float *x, int rows, int d, int8_t *y) {
    float top = 0;
    for (int r = 0; r < rows; ++r) top = std::max(top, npu::peak(x + size_t(r) * d, d));
    const float s = top > 0 ? 127 / top : 0;
    for (int i = 0; i < rows * d; i += 16) {
#if defined(__aarch64__)
        // Sumar 1,5 * 2^23 deja el entero en los bits bajos: las conversiones del A76 son lentas.
        const auto one = [&](int j) { return vreinterpretq_s16_f32(vfmaq_n_f32(vdupq_n_f32(12582912.f), vld1q_f32(x + i + j), s)); };
        vst1q_s8(y + i, vuzp1q_s8(vreinterpretq_s8_s16(vuzp1q_s16(one(0), one(4))), vreinterpretq_s8_s16(vuzp1q_s16(one(8), one(12)))));
#else
        for (int j = 0; j < 16; ++j) y[i + j] = int8_t(std::lrint(x[i + j] * s));
#endif
    }
    return top / 127;
}
// Coloca las claves o los valores de un grupo. K y V son los del grupo; lo que sobra queda a cero.
inline void pack_keys(const int8_t *x, const Group &g, int d, int8_t *K) {
    std::memset(K, 0, size_t(g.room) * d);
    for (int n = 0; n < g.have; ++n, x += d) for (int i = 0; i < d; i += 4) std::memcpy(K + size_t(n / 4) * 4 * d + i * 4 + n % 4 * 4, x + i, 4);
}
inline void pack_values(const int8_t *x, const Group &g, int d, int8_t *V) {
    std::memset(V, 0, size_t(g.room) * d);
    for (int n = 0; n < g.have; ++n, x += d) for (int i = 0; i < d; i += 16) {
        int8_t *to = V + size_t(i) * g.room + n / 4 * 64 + n % 4;
        for (int j = 0; j < 16; ++j) to[j * 4] = x[i + j];
    }
}

// y[r] = softmax(q[r] · K) · V para rows filas de d valores (múltiplo de 16, hasta 256).
// sq: escala de cada fila, que lleva ya la de la atención. sk y sv: las de cada grupo.
inline void attend_int8(const int8_t *q, const float *sq, int rows, const int8_t *K, const float *sk, const int8_t *V, const float *sv,
                        const Group *groups, int count, int d, float *y, size_t stride) {
    constexpr float kOctave = 1477.3197f;           // 1024 * log2(e)
    // Cada grupo pasa por todas las filas antes que el siguiente: claves y valores se leen de L1.
    std::vector<float> top(rows, -1e30f), sum(rows, 0.f);
    for (int r = 0; r < rows; ++r) std::fill_n(y + size_t(r) * stride, d, 0.f);
    for (int i = 0; i < count; ++i) {
        const auto &g = groups[i];
        const int8_t *k = K + size_t(g.at) * d, *v = V + size_t(g.at) * d;
        for (int r0 = 0; r0 < rows; r0 += 4) {
            // Con menos de cuatro filas, la última se repite y su copia se descarta.
            float spare[4][256], *out[4];
            const int8_t *row[4];
            int at[4];
            for (int j = 0; j < 4; ++j) {
                at[j] = std::min(r0 + j, rows - 1);
                out[j] = r0 + j < rows ? y + size_t(at[j]) * stride : spare[j];
                row[j] = q + size_t(at[j]) * d;
                if (r0 + j >= rows) std::fill_n(spare[j], d, 0.f);
            }
            const int part[] = {0, g.room == 80 ? 48 : 32, g.room};     // los pesos llevan una escala por parte
            float high[4][2], by[4];
            int8_t w[4][kGroup];
#if defined(__aarch64__)
            int32_t s[4][kGroup];
            for (int h = 0; h < 2; ++h) {
                auto m0 = vdupq_n_s32(0), m1 = m0, m2 = m0, m3 = m0;
                for (int n = part[h]; n < part[h + 1]; n += 8) {
                    int32x4_t x[4][2];
                    scores(row, k + size_t(n) * d, d, x);
                    if (n + 8 > g.have) {           // al final del grupo puede haber huecos sin clave
                        const int32_t order[] = {0, 1, 2, 3, 4, 5, 6, 7};
                        const auto have = vdupq_n_s32(g.have - n), none = vdupq_n_s32(kFloatBits - (1 << 22));
                        for (auto &a : x) for (int t = 0; t < 2; ++t) a[t] = vbslq_s32(vcltq_s32(vld1q_s32(order + 4 * t), have), a[t], none);
                    }
                    m0 = vmaxq_s32(m0, vmaxq_s32(x[0][0], x[0][1])); m1 = vmaxq_s32(m1, vmaxq_s32(x[1][0], x[1][1]));
                    m2 = vmaxq_s32(m2, vmaxq_s32(x[2][0], x[2][1])); m3 = vmaxq_s32(m3, vmaxq_s32(x[3][0], x[3][1]));
                    vst1q_s32(s[0] + n, x[0][0]); vst1q_s32(s[0] + n + 4, x[0][1]); vst1q_s32(s[1] + n, x[1][0]); vst1q_s32(s[1] + n + 4, x[1][1]);
                    vst1q_s32(s[2] + n, x[2][0]); vst1q_s32(s[2] + n + 4, x[2][1]); vst1q_s32(s[3] + n, x[3][0]); vst1q_s32(s[3] + n + 4, x[3][1]);
                }
                high[0][h] = float(vmaxvq_s32(m0) - kFloatBits); high[1][h] = float(vmaxvq_s32(m1) - kFloatBits);
                high[2][h] = float(vmaxvq_s32(m2) - kFloatBits); high[3][h] = float(vmaxvq_s32(m3) - kFloatBits);
            }
#else
            int32_t s[4][kGroup];
            for (int j = 0; j < 4; ++j) for (int h = 0; h < 2; ++h) {
                int most = -(1 << 22);
                for (int n = part[h]; n < part[h + 1]; ++n) {
                    int x = 0;
                    for (int t = 0; t < d; ++t) x += row[j][t] * k[size_t(n / 4) * 4 * d + t / 4 * 16 + n % 4 * 4 + t % 4];
                    most = std::max(most, s[j][n] = n < g.have ? x : -(1 << 22));
                }
                high[j][h] = float(most);
            }
#endif
            for (int j = 0; j < 4; ++j) {
                by[j] = kOctave * sq[at[j]] * sk[i];
                const float most = std::max(high[j][0], high[j][1]) * by[j];
                if (r0 + j >= rows || most <= top[at[j]]) continue;
                const float less = std::exp2((top[at[j]] - most) / 1024);
                sum[at[j]] *= less;
                for (int t = 0; t < d; ++t) out[j][t] *= less;
                top[at[j]] = most;
            }
            // Mayor peso de cada parte, sobre 1024, y con él la escala de sus pesos.
            float peak[8], fit[8], back[2][4];
            for (int e = 0; e < 8; ++e) peak[e] = std::max(-24576.f, high[e / 2][e % 2] * by[e / 2] - top[at[e / 2]]) * (.693147181f / 1024);
#if defined(__aarch64__)
            for (int e = 0; e < 8; e += 4) vst1q_f32(peak + e, vmulq_n_f32(exp4(vld1q_f32(peak + e)), 1024));
#else
            for (auto &x : peak) x = 1024 * std::exp(x);
#endif
            // Una parte que no llega a 1/60000 de lo que ya pesa la fila no cambia nada.
            for (int e = 0; e < 8; ++e) { fit[e] = peak[e] < 2e-3f || peak[e] < sum[at[e / 2]] * 4e-7f ? 0 : 127 / peak[e]; back[e % 2][e / 2] = fit[e] > 0 ? sv[i] / fit[e] : 0; }
            for (int j = 0; j < 4; ++j) {
#if defined(__aarch64__)
                // z = 1024 * log2(e) * (puntuación - máximo), en enteros de 16 bits
                const auto from = vdupq_n_f32(float(double(kFloatBase) * (1 - double(by[j])) - top[at[j]])), least = vdupq_n_f32(kFloatBase - 24576);
                const auto fixed = [&](int n) { return vreinterpretq_s16_f32(vmaxq_f32(vfmaq_n_f32(from, vreinterpretq_f32_s32(vld1q_s32(s[j] + n)), by[j]), least)); };
                auto total = vdupq_n_f16(0);
                for (int h = 0; h < 2; ++h) for (int n = part[h]; n < part[h + 1]; n += 16) {
                    const auto a = power(vuzp1q_s16(fixed(n), fixed(n + 4))), b = power(vuzp1q_s16(fixed(n + 8), fixed(n + 12)));
                    total = vaddq_f16(total, vaddq_f16(a, b));
                    const auto whole = [&](float16x8_t x) { return vreinterpretq_s8_f16(vfmaq_n_f16(vdupq_n_f16(1536.f), x, float16_t(fit[j * 2 + h]))); };
                    vst1q_s8(w[j] + n, vuzp1q_s8(whole(a), whole(b)));
                }
                if (r0 + j < rows) sum[at[j]] += vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(total)), vcvt_high_f32_f16(total)));
#else
                for (int h = 0; h < 2; ++h) for (int n = part[h]; n < part[h + 1]; ++n) {
                    const float p = 1024 * std::exp2(std::max(-24576.f, s[j][n] * by[j] - top[at[j]]) / 1024);
                    if (r0 + j < rows) sum[at[j]] += p;
                    w[j][n] = int8_t(std::lrint(p * fit[j * 2 + h]));
                }
#endif
            }
            for (int h = 0; h < 2; ++h) {
                if (back[h][0] == 0 && back[h][1] == 0 && back[h][2] == 0 && back[h][3] == 0) continue;
#if defined(__aarch64__)
                gather(w[0] + part[h], kGroup, v + part[h] * 16, part[h + 1] - part[h], g.room, d, back[h], out);
#else
                for (int j = 0; j < 4; ++j) for (int t = 0; t < d; ++t) {
                    int x = 0;
                    for (int n = part[h]; n < part[h + 1]; ++n) x += w[j][n] * v[t / 16 * 16 * g.room + n / 4 * 64 + t % 16 * 4 + n % 4];
                    out[j][t] += back[h][j] * x;
                }
#endif
            }
        }
    }
    for (int r = 0; r < rows; ++r) { const float scale = 1 / sum[r]; for (int t = 0; t < d; ++t) y[size_t(r) * stride + t] *= scale; }
}
} // namespace edge::qwen35
