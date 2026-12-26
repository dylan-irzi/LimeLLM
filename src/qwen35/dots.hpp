// Núcleos INT8 de la atención en CPU: puntuaciones, exponencial y suma de valores. Los usan el
// codificador de imágenes (attention.hpp) y el texto de Gemma 4 (src/gemma4/memory.hpp).
#pragma once
#include <cstddef>
#include <cstdint>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace edge::qwen35 {
#if defined(__aarch64__)
// Los dos productos van en ensamblador: GCC 10 reordena los SDOT, se queda sin registros y tarda
// el doble. Los acumuladores empiezan en los bits de 1,5 * 2^23, de modo que, leídos como F32,
// valen esa constante más la suma. Sirve mientras la suma no pase de 2^22.
constexpr int32_t kFloatBits = 0x4B400000;
constexpr float kFloatBase = 12582912.f;

// s[r] = q[r] · K para cuatro filas y ocho claves.
__attribute__((always_inline)) inline void scores(const int8_t *const q[4], const int8_t *k, int d, int32x4_t s[4][2]) {
    const int8_t *l = k + 4 * d, *qa = q[0], *qb = q[1], *qc = q[2], *qe = q[3];
    auto a0 = vdupq_n_s32(kFloatBits), a1 = a0, b0 = a0, b1 = a0, c0 = a0, c1 = a0, e0 = a0, e1 = a0;
    long left = d;
#define EDGE_LANE(L) "ldr q0, [%[k]], #16\n ldr q1, [%[l]], #16\n" \
        "sdot %[a0].4s, v0.16b, v4.4b[" #L "]\n sdot %[a1].4s, v1.16b, v4.4b[" #L "]\n sdot %[b0].4s, v0.16b, v5.4b[" #L "]\n sdot %[b1].4s, v1.16b, v5.4b[" #L "]\n" \
        "sdot %[c0].4s, v0.16b, v6.4b[" #L "]\n sdot %[c1].4s, v1.16b, v6.4b[" #L "]\n sdot %[e0].4s, v0.16b, v7.4b[" #L "]\n sdot %[e1].4s, v1.16b, v7.4b[" #L "]\n"
    __asm__("1:\n ldr q4, [%[qa]], #16\n ldr q5, [%[qb]], #16\n ldr q6, [%[qc]], #16\n ldr q7, [%[qe]], #16\n subs %[left], %[left], #16\n"
            EDGE_LANE(0) EDGE_LANE(1) EDGE_LANE(2) EDGE_LANE(3) "b.gt 1b\n"
            : [a0] "+w"(a0), [a1] "+w"(a1), [b0] "+w"(b0), [b1] "+w"(b1), [c0] "+w"(c0), [c1] "+w"(c1), [e0] "+w"(e0), [e1] "+w"(e1),
              [k] "+r"(k), [l] "+r"(l), [qa] "+r"(qa), [qb] "+r"(qb), [qc] "+r"(qc), [qe] "+r"(qe), [left] "+r"(left)
            : : "v0", "v1", "v4", "v5", "v6", "v7", "cc", "memory");
#undef EDGE_LANE
    s[0][0] = a0; s[0][1] = a1; s[1][0] = b0; s[1][1] = b1; s[2][0] = c0; s[2][1] = c1; s[3][0] = e0; s[3][1] = e1;
}
// 1024 * 2^(z / 1024) para z entre -24576 y 0, error relativo 1e-3, el redondeo de F16.
// Con los diez bits bajos de z se forma el F16 1 + f, el polinomio da 2^f y el resto de z se suma
// al exponente. Las multiplicaciones de enteros costarían el doble: el A76 hace una cada dos ciclos.
inline float16x8_t power(int16x8_t z) {
    const auto low = vdupq_n_s16(1023);
    const auto m = vreinterpretq_f16_s16(vorrq_s16(vandq_s16(z, low), vdupq_n_s16(0x3C00)));
    const auto p = vfmaq_f16(vdupq_n_f16(.4521344f), m, vfmaq_f16(vdupq_n_f16(.4777728f), m, vfmaq_f16(vdupq_n_f16(-.0080065f), m, vdupq_n_f16(.0780246f))));
    return vreinterpretq_f16_s16(vaddq_s16(vreinterpretq_s16_f16(p), vaddq_s16(vbicq_s16(z, low), vdupq_n_s16(10 << 10))));
}
// y[r] += f[r] * suma de w[r][n] * V[n] para cuatro filas y n claves (múltiplo de 16).
// next: distancia entre una fila de w y la siguiente. room: claves del grupo de V.
inline void gather(const int8_t *w, long next, const int8_t *V, int n, int room, int d, const float f[4], float *const y[4]) {
    const auto by = vld1q_f32(f);
    for (int i = 0; i < d; i += 16) {
        const int8_t *wa = w, *wb = w + next, *wc = wb + next, *we = wc + next, *v = V + std::size_t(i) * room;
        long left = n;
        // Acumuladores: de v16 a v31, cuatro por fila.
#define EDGE_ROW(A, B, C, E, Q, L) "sdot v" #A ".4s, v0.16b, " Q ".4b[" #L "]\n sdot v" #B ".4s, v1.16b, " Q ".4b[" #L "]\n sdot v" #C ".4s, v2.16b, " Q ".4b[" #L "]\n sdot v" #E ".4s, v3.16b, " Q ".4b[" #L "]\n"
#define EDGE_LANE(L) "ldp q0, q1, [%[v]], #32\n ldp q2, q3, [%[v]], #32\n" EDGE_ROW(16, 17, 18, 19, "v4", L) EDGE_ROW(20, 21, 22, 23, "v5", L) EDGE_ROW(24, 25, 26, 27, "v6", L) EDGE_ROW(28, 29, 30, 31, "v7", L)
#define EDGE_PUT(Y, A, B, C, E, R) "ldp q0, q1, [%[" Y "]]\n ldp q2, q3, [%[" Y "], #32]\n" \
            "fsub v" #A ".4s, v" #A ".4s, v7.4s\n fsub v" #B ".4s, v" #B ".4s, v7.4s\n fsub v" #C ".4s, v" #C ".4s, v7.4s\n fsub v" #E ".4s, v" #E ".4s, v7.4s\n" \
            "fmla v0.4s, v" #A ".4s, %[by].s[" #R "]\n fmla v1.4s, v" #B ".4s, %[by].s[" #R "]\n" \
            "fmla v2.4s, v" #C ".4s, %[by].s[" #R "]\n fmla v3.4s, v" #E ".4s, %[by].s[" #R "]\n stp q0, q1, [%[" Y "]]\n stp q2, q3, [%[" Y "], #32]\n"
#define EDGE_SET(A, B, C, E) "dup v" #A ".4s, %w[bits]\n dup v" #B ".4s, %w[bits]\n dup v" #C ".4s, %w[bits]\n dup v" #E ".4s, %w[bits]\n"
        // volatile: escribe en memoria, y sin él el compilador lo borra porque nadie usa sus salidas.
        __asm__ volatile(EDGE_SET(16, 17, 18, 19) EDGE_SET(20, 21, 22, 23) EDGE_SET(24, 25, 26, 27) EDGE_SET(28, 29, 30, 31)
                "1:\n ldr q4, [%[wa]], #16\n ldr q5, [%[wb]], #16\n ldr q6, [%[wc]], #16\n ldr q7, [%[we]], #16\n subs %[left], %[left], #16\n"
                EDGE_LANE(0) EDGE_LANE(1) EDGE_LANE(2) EDGE_LANE(3) "b.gt 1b\n"
                "dup v7.4s, %w[bits]\n"
                EDGE_PUT("ya", 16, 17, 18, 19, 0) EDGE_PUT("yb", 20, 21, 22, 23, 1) EDGE_PUT("yc", 24, 25, 26, 27, 2) EDGE_PUT("ye", 28, 29, 30, 31, 3)
                : [v] "+r"(v), [wa] "+r"(wa), [wb] "+r"(wb), [wc] "+r"(wc), [we] "+r"(we), [left] "+r"(left)
                : [ya] "r"(y[0] + i), [yb] "r"(y[1] + i), [yc] "r"(y[2] + i), [ye] "r"(y[3] + i), [by] "x"(by), [bits] "r"(kFloatBits)
                : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "cc", "memory");
#undef EDGE_SET
#undef EDGE_PUT
#undef EDGE_LANE
#undef EDGE_ROW
    }
}
#endif
} // namespace edge::qwen35
