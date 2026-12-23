// Contrasta los kernels con un cálculo directo. Mismo código en x86 y ARM64.
#include "attention.hpp"
#include "draft_head.hpp"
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
            quant_a(x.data(), K, m0, m1, {size_t(T), kA}, K, A.data(), sa.data(), F);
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
        for (int part = 0; part < 2; ++part) dequant_c(C.data(), 0, M, {size_t(T), kC}, N, sa.data(), sb.data(), y.data(), N, part, F);
        double d = 0, s = 0;
        for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) {
            double e = 0;
            for (int k = 0; k < K; ++k) e += double(x[m * K + k]) * w[n * K + k];
            d += (e - y[m * N + n] / 2) * (e - y[m * N + n] / 2); s += e * e;
        }
        check(std::sqrt(d / s) < (dual ? .01 : .05), "Y");
        // El diseño normal debe dar los mismos valores.
        std::vector<int8_t> An(T * K);
        std::vector<int32_t> Cn(T * N);
        std::vector<float> y2(M * N);
        quant_a(x.data(), K, 0, M, {1, size_t(K)}, K, An.data(), sa.data(), F);
        for (int m = 0; m < M; ++m) for (int k = 0; k < K; ++k) for (int f = 0; f <= F; f += R)
            check(An[(m + f) * K + k] == A[k / 16 * T * 16 + (m + f) * 16 + k % 16], "A normal");
        for (int m = 0; m < T; ++m) for (int n = 0; n < N; ++n) Cn[m * N + n] = C[n / 4 * T * 4 + m * 4 + n % 4];
        for (int part = 0; part < 2; ++part) dequant_c(Cn.data(), 0, M, {1, size_t(N)}, N, sa.data(), sb.data(), y2.data(), N, part, F);
        check(y2 == y, "C normal");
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
    std::vector<float> in, out;
    for (float v = -12; v < 12; v += .00137f) in.push_back(v);
    in.push_back(1e-6f); in.push_back(-1e-6f); in.push_back(0); in.push_back(100);
    out.resize(in.size());
    tanh_f32(in.data(), out.data(), in.size());
    for (size_t i = 0; i < in.size(); ++i) check(std::fabs(out[i] - std::tanh(double(in[i]))) < 3e-7, "tanh");
    // Atención: máscara causal, filas sin claves visibles al principio y nq no múltiplo de 4.
    for (int nq : {1, 7, 70}) for (int nkv : {1, 64, 203}) {
        const int dk = 256, dv = 256, nb = dk / 32;
        std::normal_distribution<float> g(0, 1);
        std::vector<float> q(nq * dk), out2(nq * dv);
        std::vector<Q8Block> K(nkv * nb), V(nkv * nb);
        std::vector<uint16_t> mask(nq * nkv);
        for (auto &e : q) e = g(rng);
        for (auto *t : {&K, &V}) for (auto &b : *t) { b.d = 0x2400 + rng() % 512; for (auto &e : b.q) e = int(rng() % 255) - 127; }
        std::vector<const float *> qp(nq);
        std::vector<const uint16_t *> mp(nq);
        std::vector<float *> op(nq);
        for (int i = 0; i < nq; ++i) {
            for (int k = 0; k < nkv; ++k) mask[i * nkv + k] = k > nkv - nq + i || (k < nkv / 2 && i % 3 == 1) ? 0xFC00 : 0;
            mask[i * nkv + nkv - 1] = 0;
            qp[i] = &q[i * dk]; mp[i] = &mask[i * nkv]; op[i] = &out2[i * dv];
        }
        attention_q8({qp.data(), mp.data(), op.data(), nq, dk, dv, nkv, reinterpret_cast<uint8_t *>(K.data()),
                      reinterpret_cast<uint8_t *>(V.data()), size_t(nb) * 34, size_t(nb) * 34, .5f});
        double d = 0, n = 0;
        for (int i = 0; i < nq; ++i) {
            std::vector<double> s(nkv, -1e300), y(dv);
            double best = -1e300, sum = 0;
            for (int k = 0; k < nkv; ++k) if (!mask[i * nkv + k]) {
                double a = 0;
                for (int b = 0; b < nb; ++b) {
                    const double dq = peak(&q[i * dk + b * 32], 32) / 127, dk2 = half_to_float(K[k * nb + b].d);
                    for (int e = 0; e < 32; ++e) a += std::nearbyint(q[i * dk + b * 32 + e] / dq) * dq * dk2 * K[k * nb + b].q[e];
                }
                best = std::max(best, s[k] = a * .5);
            }
            for (int k = 0; k < nkv; ++k) if (!mask[i * nkv + k]) {
                const double e = std::exp(s[k] - best);
                sum += e;
                for (int c = 0; c < dv; ++c) y[c] += e * half_to_float(V[k * nb + c / 32].d) * V[k * nb + c / 32].q[c % 32];
            }
            for (int c = 0; c < dv; ++c) { const double r = y[c] / sum, e = out2[i * dv + c] - r; d += e * e; n += r * r; }
        }
        check(std::sqrt(d / n) < 1e-4, "atención");
    }
    {   // Cabeza por grupos: con todos los grupos coincide con el producto completo; con menos, solo rellena los suyos.
        constexpr int W = 64, C = 16, N = 256;
        edge::DraftHead h;
        h.width = W; h.clusters = C; h.tokens = N;
        std::normal_distribution<float> g(0, 1);
        std::vector<float> x(W);
        for (auto &e : x) e = g(rng);
        h.centroids.resize(C * W);
        for (auto &e : h.centroids) e = g(rng);
        h.order.resize(N);
        for (int i = 0; i < N; ++i) h.order[i] = (i * 37) % N;
        std::vector<Q8Block> w(N * W / 32);
        for (auto &b : w) { b.d = 0x2400 + rng() % 512; for (auto &e : b.q) e = int(rng() % 255) - 127; }
        for (int top : {C, 3}) {
            h.top = top;
            std::vector<float> out(N, -INFINITY);
            h.choose(x.data());
            h.score(reinterpret_cast<uint8_t *>(w.data()), W / 32 * 34, 0, 1, out.data());
            h.score(reinterpret_cast<uint8_t *>(w.data()), W / 32 * 34, 1, top, out.data());
            int filled = 0;
            double err = 0, norm = 0;
            for (int i = 0; i < N; ++i) if (std::isfinite(out[i])) {
                ++filled;
                double y = 0;
                for (int e = 0; e < W; ++e) y += double(x[e]) * w[i * W / 32 + e / 32].q[e % 32] * half_to_float(w[i * W / 32 + e / 32].d);
                err += (out[i] - y) * (out[i] - y); norm += y * y;
            }
            check(filled == top * N / C && std::sqrt(err / norm) < .01, "cabeza por grupos");
        }
    }
#if defined(__aarch64__)
    for (float v = -16; v <= 0; v += .0031f) {
        const double y = vgetq_lane_f16(exp16_neg(vdupq_n_f16(v)), 0), z = std::exp(double(vgetq_lane_f16(vdupq_n_f16(v), 0)));
        check(std::fabs(y - z) < 3e-3 * z + 1.2e-7, "exp16");
    }
    check(vgetq_lane_f16(exp16_neg(vdupq_n_f16(-INFINITY)), 0) < 1e-7f, "exp16 -inf");
#endif
    // Tramos de claves unidos y tesela NPU simulada con enteros exactos: mismo resultado que attention_q8.
    {
        const int d = 64, nb = 2, M = 8, T = 96, keys = 90, nq = 7;
        std::normal_distribution<float> g(0, 1);
        std::vector<float> q(nq * d), ref(nq * d), acc(nq * d), out(nq * d), top(nq), sum(nq);
        std::vector<Q8Block> K(keys * nb), V(keys * nb);
        std::vector<uint16_t> mask(nq * keys);
        for (auto &e : q) e = g(rng);
        for (auto *t : {&K, &V}) for (auto &b : *t) { b.d = 0x2400 + rng() % 512; for (auto &e : b.q) e = int(rng() % 255) - 127; }
        std::vector<const float *> qp(nq);
        std::vector<const uint16_t *> mp(nq);
        std::vector<float *> rp(nq), ap(nq);
        for (int i = 0; i < nq; ++i) {
            for (int k = 0; k < keys; ++k) mask[i * keys + k] = k > 80 + i ? 0xFC00 : 0;
            qp[i] = &q[i * d]; mp[i] = &mask[i * keys]; rp[i] = &ref[i * d]; ap[i] = &acc[i * d];
        }
        AttnJob j{qp.data(), mp.data(), rp.data(), nq, d, d, keys, reinterpret_cast<uint8_t *>(K.data()), reinterpret_cast<uint8_t *>(V.data()), size_t(nb) * 34, size_t(nb) * 34, .5f};
        attention_q8(j);
        auto error = [&] { double a = 0, b = 0; for (int i = 0; i < nq * d; ++i) { a += std::pow(out[i] - ref[i], 2); b += double(ref[i]) * ref[i]; } return std::sqrt(a / b); };
        std::vector<float> t(nq, -std::numeric_limits<float>::infinity()), s(nq);
        for (int part = 0; part < 2; ++part) {
            auto h = j; h.out = ap.data(); h.top = top.data(); h.sum = sum.data(); h.from = part * 64; h.to = part ? keys : 64;
            attention_q8(h);
            for (int i = 0; i < nq; ++i) attention_join(t[i], s[i], &out[i * d], top[i], sum[i], &acc[i * d], d);
        }
        for (int i = 0; i < nq * d; ++i) out[i] /= s[i / d];
        check(error() < 1e-5, "unión de tramos");
        std::vector<int8_t> k8(T * d), v8(T * d), q8(nq * d), A(2 * M * T);
        std::vector<int32_t> C(M * T);
        std::vector<float> sk(T, 1), sv(T, 1), gain(T), sq(M);
        float peakv = 0;
        for (int k = 0; k < keys; ++k) { sk[k] = requant_q8(&K[k * nb], nb, &k8[k * d]); sv[k] = requant_q8(&V[k * nb], nb, &v8[k * d]); peakv = std::max(peakv, sv[k]); }
        for (int k = 0; k < T; ++k) gain[k] = k < keys ? sv[k] / peakv : 0;
        for (int i = 0; i < nq; ++i) {
            sq[i] = peak(&q[i * d], d) / 127;
            for (int e = 0; e < d; ++e) q8[i * d + e] = std::nearbyint(q[i * d + e] / sq[i]);
            for (int k = 0; k < T; ++k) { int32_t c = 0; for (int e = 0; e < d; ++e) c += q8[i * d + e] * k8[k * d + e]; C[k / 4 * M * 4 + i * 4 + k % 4] = c; }
            sq[i] *= .5f;
        }
        softmax_tile({C.data(), A.data(), M, T, nq, keys, sq.data(), sk.data(), gain.data(), mp.data(), top.data(), sum.data()});
        for (int i = 0; i < nq; ++i) for (int e = 0; e < d; ++e) {
            double y = 0;
            for (int k = 0; k < T; ++k) {
                const int at = k / 16 * 2 * M * 16 + k % 16;
                y += (A[at + i * 16] + A[at + (M + i) * 16] / 254.) * v8[k * d + e];
            }
            out[i * d + e] = y * peakv / 127 / sum[i];
        }
        std::printf("tesela NPU: error relativo %.5f\n", error());
        check(error() < .02, "tesela NPU");
    }
    std::puts("kernels OK");
}
