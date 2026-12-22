// Contrasta los kernels con un cálculo directo. Mismo código en x86 y ARM64.
#include "kernels.hpp"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
using namespace edge::npu;
static void check(bool ok, const char *what) { if (!ok) { std::fprintf(stderr, "FALLO %s\n", what); std::exit(1); } }

int main() {
    std::mt19937 rng(3);
    std::normal_distribution<float> g;
    const int K = 96, N = 64;
    for (int M : {1, 2, 3, 4, 5, 31, 32}) for (bool dual : {false, true}) {
        const int R = 32, F = dual ? R : 0, T = R + F;
        std::vector<float> x(M * K), y(M * N, 7), sa(M), sb(N), w(N * K);
        for (auto &v : x) v = g(rng);
        for (int m = 0; m < M; ++m) x[m * K + 5] = 40;   // valor atípico
        const size_t rb = K / 32 * kQ4Block;
        std::vector<uint8_t> q(rb * N);
        for (int n = 0; n < N; ++n) for (int b = 0; b < K / 32; ++b) {
            uint8_t *p = &q[n * rb + b * kQ4Block];
            const uint16_t h = uint16_t((rng() % 2 << 15) | (11 << 10) | (rng() % 1024));
            std::memcpy(p, &h, 2);
            for (int i = 2; i < kQ4Block; ++i) p[i] = uint8_t(rng());
            for (int i = 0; i < 32; ++i)
                w[n * K + b * 32 + i] = half_to_float(h) * ((i < 16 ? p[2 + i] & 15 : p[2 + i - 16] >> 4) - 8);
        }
        std::vector<int8_t> A(T * K), B(N * K);
        std::vector<int32_t> C(T * N);
        for (int n = 0; n < N; ++n) sb[n] = q4_row_scale(&q[n * rb], K);
        for (int n = 0; n < N; n += 32) pack_q4_group(&q[n * rb], rb, 0, K, &sb[n], &B[n * K]);
        for (int n = 0; n < N; ++n) for (int k = 0; k < K; ++k)
            check(std::fabs(B[n / 32 * 32 * K + k / 32 * 1024 + n % 32 * 32 + k % 32] * sb[n] - w[n * K + k]) <= sb[n] * .51f, "B");
        for (int m0 = 0; m0 < M; m0 += 4) {             // tramos como en los hilos
            const int m1 = std::min(M, m0 + 4);
            scale_a(x.data(), K, m0, m1, K, sa.data());
            quant_a(x.data(), K, m0, m1, T, K, A.data(), sa.data(), F);
        }
        for (int m = 0; m < M; ++m) for (int k = 0; k < K; ++k) {
            double v = A[k / 16 * T * 16 + m * 16 + k % 16];
            if (dual) v += A[k / 16 * T * 16 + (m + F) * 16 + k % 16] / 254.;
            check(std::fabs(v * sa[m] - x[m * K + k]) <= sa[m] * (dual ? .0025 : .51), dual ? "A dual" : "A");
        }
        for (int m = 0; m < T; ++m) for (int n = 0; n < N; ++n) {
            int s = 0;
            for (int k = 0; k < K; ++k) s += A[k / 16 * T * 16 + m * 16 + k % 16] * B[n / 32 * 32 * K + k / 32 * 1024 + n % 32 * 32 + k % 32];
            C[n / 4 * T * 4 + m * 4 + n % 4] = s;
        }
        for (int part = 0; part < 2; ++part) dequant_c(C.data(), 0, M, T, N, sa.data(), sb.data(), y.data(), N, part, F);
        double d = 0, s = 0;
        for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) {
            double e = 0;
            for (int k = 0; k < K; ++k) e += double(x[m * K + k]) * w[n * K + k];
            d += (e - y[m * N + n] / 2) * (e - y[m * N + n] / 2); s += e * e;
        }
        check(std::sqrt(d / s) < (dual ? .01 : .05), "Y");
        std::vector<uint16_t> bf(N * K);
        for (int i = 0; i < N * K; ++i) { uint32_t b; std::memcpy(&b, &w[i], 4); bf[i] = b >> 16; }
        mul_bf16(bf.data(), K, 0, 28, x.data(), M, y.data(), N);
        mul_bf16(bf.data(), K, 28, N, x.data(), M, y.data(), N);
        for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) {
            double e = 0, a = 0;
            for (int k = 0; k < K; ++k) { const double t = double(x[m * K + k]) * bf16(bf[n * K + k]); e += t; a += std::fabs(t); }
            check(std::fabs(e - y[m * N + n]) <= a * 1e-6 + 1e-6, "BF16");
        }
    }
    std::puts("kernels OK");
}
