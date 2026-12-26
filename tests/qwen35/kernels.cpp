// Contrasta los núcleos de src/qwen35 con un cálculo directo. Mismo código en x86 y ARM64.
// Con un argumento mide además cada uno en un hilo.
#include "qwen35/attention.hpp"
#include "qwen35/matrices.hpp"
#include <chrono>
#include <cstdio>
#include <random>
using namespace edge::qwen35;
static int failures = 0;
static void check(double error, double limit, const char *what) {
    const bool ok = error <= limit;
    std::printf("%-28s %.2e %s\n", what, error, ok ? "bien" : "FALLO");
    failures += !ok;
}
template <class A, class B> double distance(const A &a, const B &b, size_t n) {
    double d = 0, s = 1e-30;
    for (size_t i = 0; i < n; ++i) { d += (double(a[i]) - b[i]) * (double(a[i]) - b[i]); s += double(b[i]) * b[i]; }
    return std::sqrt(d / s);
}
template <class F> void timed(const char *what, double work, F f) {
    double best = 1e30;
    for (int i = 0; i < 7; ++i) {
        const auto t = std::chrono::steady_clock::now();
        f();
        best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
    }
    std::printf("  %-26s %8.1f us  %6.1f G/s\n", what, best * 1e6, work / best / 1e9);
}

int main(int argc, char **) {
    const bool bench = argc > 1;
    std::mt19937 rng(5);
    std::normal_distribution<float> g;
    auto random = [&](size_t n) { std::vector<float> v(n); for (auto &x : v) x = g(rng); return v; };
    // Una matriz con pesos w[N][K] en memoria normal.
    auto pack = [](Unit &u, Shape &s, const std::vector<float> &w) {
        u.shape = &s;
        u.scale.resize(s.N);
        u.columns = std::make_unique<std::atomic<const int8_t *>[]>(s.K);
        for (int n = 0; n < s.N; ++n) u.scale[n] = edge::npu::peak(&w[size_t(n) * s.K], s.K) / 127;
        for (size_t i = 0; i < s.blocks.size(); ++i) {
            const auto &x = s.blocks[i];
            u.own[i] = buffer<int8_t>(size_t(x.K) * x.N);
            u.b[i] = u.own[i].get();
            for (int n = 0; n < x.N; n += 32) edge::npu::pack_f32_group(&w[size_t(x.n + n) * s.K], s.K, x.k, x.K, &u.scale[x.n + n], u.b[i] + size_t(n) * x.K);
        }
    };
    auto prepare = [](Slot &t, const Shape &s) {
        t.own_a = buffer<int8_t>(size_t(s.K) * kRows); t.a = t.own_a.get();
        t.own_c = buffer<int32_t>(size_t(s.N) * kRows); t.mine = t.own_c.get();
        t.cpu = true;
    };
    for (auto [K, N] : {std::pair{4096, 96}, {512, 544}, {9216, 96}, {256, 256}}) {
        Shape s(K, N);
        int cells = 0;
        for (auto &x : s.blocks) cells += x.K && x.N ? x.K * x.N : K * N;     // ninguno vacío
        check(cells != K * N, 0, "bloques");
        Unit u;
        const auto w = random(size_t(K) * N);
        pack(u, s, w);
        Slot t;
        prepare(t, s);
        for (int rows : {80, 64, 7, 1}) {
            t.size = rows > 64;
            auto x = random(size_t(rows) * K);
            for (int m = 0; m < rows; ++m) for (int e = 0; e < 4; ++e) x[size_t(m) * K + (e * 700 + m) % K] *= 200;
            auto copy = x;
            for (int m = 0; m < rows; m += 4) t.quantize(u, &copy[size_t(m) * K], m, std::min(4, rows - m));
            for (int i = 0; i < chunks(s); ++i) multiply(u, t, rows, i);
            std::vector<float> y(rows * N), want(rows * N);
            for (int m = 0; m < rows; ++m) {
                t.read(u, m, 0, N, &y[m * N]);
                for (int n = 0; n < N; ++n) want[m * N + n] = dot(&x[size_t(m) * K], &w[size_t(n) * K], K);
            }
            check(distance(y, want, y.size()), .012, "producto INT8");
        }
    }
    // Giro: conserva los productos, reparte un valor extremo y, con él, INT8 sin apartar nada da un error mucho menor.
    for (int K : {256, 1536, 2048, 6144}) {
        check(!can_turn(K), 0, "tamaño que se puede girar");
        auto x = random(K), y = random(K);
        const float before = dot(x.data(), y.data(), K), norm = dot(x.data(), x.data(), K);
        turn(x.data(), K);
        turn(y.data(), K);
        check(std::fabs(dot(x.data(), y.data(), K) - before) / norm, 1e-5, "giro, producto");
        check(std::fabs(dot(x.data(), x.data(), K) - norm) / norm, 1e-5, "giro, norma");
        std::vector<float> one(K);
        one[K / 3] = 1;
        turn(one.data(), K);
        check(edge::npu::peak(one.data(), K), 1.01 / std::sqrt(double(K & -K)), "giro, valor extremo");
    }
    check(can_turn(1280), 0, "tamaño que no se puede girar");
    {
        const int K = 1536, N = 96;
        Shape s(K, N);
        auto w = random(size_t(N) * K), x = random(size_t(8) * K);
        for (int m = 0; m < 8; ++m) for (int e = 0; e < 12; ++e) x[size_t(m) * K + (e * 700 + m) % K] *= 200;      // más extremos de los que se apartan
        double error[2];
        for (int turned = 0; turned < 2; ++turned) {
            auto a = w, b = x;
            Unit u;
            u.turned = turned;
            if (turned) for (int n = 0; n < N; ++n) turn(&a[size_t(n) * K], K);
            pack(u, s, a);
            Slot t;
            prepare(t, s);
            for (int m = 0; m < 8; m += 4) t.quantize(u, &b[size_t(m) * K], m, 4);
            for (int i = 0; i < chunks(s); ++i) multiply(u, t, 8, i);
            std::vector<float> y(8 * N), want(8 * N);
            for (int m = 0; m < 8; ++m) { t.read(u, m, 0, N, &y[m * N]); for (int n = 0; n < N; ++n) want[m * N + n] = dot(&x[size_t(m) * K], &w[size_t(n) * K], K); }
            error[turned] = distance(y, want, y.size());
        }
        check(error[1], std::min(.015, error[0] / 2), "producto INT8 girado");
    }
    // Atención en 8 bits frente al cálculo directo, con claves muy parecidas a su fila.
    for (auto [n, rows] : {std::pair{4, 1}, {32, 4}, {140, 7}, {1000, 80}, {6400, 80}}) {
        if (n == 6400 && !bench) continue;
        const int d = 64;
        auto q = random(size_t(rows) * d), k = random(size_t(n) * d), v = random(size_t(n) * d);
        for (int t = 0; t < n; ++t) for (int i = 0; i < d; ++i) { k[size_t(t) * d + i] += .5f * q[size_t(t % rows) * d + i]; v[size_t(t) * d + i] *= 1 + t % 5; }
        std::vector<Group> groups;
        for (int at = 0; at < n; at += groups.back().have) { const int room = groups.size() % 2 ? 80 : 64; groups.push_back({at, std::min(room, n - at), room}); }
        auto K = buffer<int8_t>(size_t(n + kGroup) * d), V = buffer<int8_t>(size_t(n + kGroup) * d), Q = buffer<int8_t>(rows * d);
        std::vector<float> sq(rows), sk(groups.size()), sv(groups.size()), y(size_t(rows) * d), want(y.size());
        std::vector<int8_t> small(kGroup * d);
        for (int r = 0; r < rows; ++r) sq[r] = to_int8(&q[size_t(r) * d], 1, d, &Q[size_t(r) * d]) / 8;
        for (size_t i = 0; i < groups.size(); ++i) {
            const auto &g = groups[i];
            const size_t at = size_t(g.at) * d;
            sk[i] = to_int8(&k[at], g.have, d, small.data()); pack_keys(small.data(), g, d, &K[at]);
            sv[i] = to_int8(&v[at], g.have, d, small.data()); pack_values(small.data(), g, d, &V[at]);
        }
        const auto run = [&] { attend_int8(Q.get(), sq.data(), rows, K.get(), sk.data(), V.get(), sv.data(), groups.data(), int(groups.size()), d, y.data(), d); };
        run();
        for (int r = 0; r < rows; ++r) {
            std::vector<double> p(n);
            double sum = 0, top = -1e30;
            for (int t = 0; t < n; ++t) top = std::max(top, p[t] = dot(&q[size_t(r) * d], &k[size_t(t) * d], d) / 8.);
            for (auto &x : p) sum += x = std::exp(x - top);
            for (int i = 0; i < d; ++i) { double s = 0; for (int t = 0; t < n; ++t) s += p[t] / sum * v[size_t(t) * d + i]; want[size_t(r) * d + i] = float(s); }
        }
        check(distance(y, want, y.size()), .03, "atención INT8");
        if (bench) timed("atención INT8", double(n) * rows * d * 2, run);
    }
    const int S = 128, R = 47;
    {   // DeltaNet frente a la recurrencia literal, con decaimientos extremos.
        const auto k = random(R * S), q = random(R * S), v = random(R * S), start = random(S * S);
        std::vector<float> decay(R), beta(R), kk = k;
        for (int r = 0; r < R; ++r) {
            const float inv = 1 / std::sqrt(dot(&k[r * S], &k[r * S], S));
            for (int i = 0; i < S; ++i) kk[r * S + i] *= inv;
            decay[r] = r == 9 ? 0 : r == 20 ? 1e-20f : .3f + .01f * r;
            beta[r] = .02f * r;
        }
        auto a = start, b = start;
        std::vector<float> y(R * S), want(R * S);
        for (int r = 0; r < R; ++r) for (int j = 0; j < S; ++j) {
            float *row = &b[j * S];
            for (int i = 0; i < S; ++i) row[i] *= decay[r];
            const float d = (v[r * S + j] - dot(row, &kk[r * S], S)) * beta[r];
            for (int i = 0; i < S; ++i) row[i] += d * kk[r * S + i];
            want[r * S + j] = dot(row, &q[r * S], S);
        }
        gated_delta(a.data(), kk.data(), q.data(), v.data(), decay.data(), beta.data(), R, y.data(), S);
        check(distance(y, want, y.size()), 2e-5, "DeltaNet, salida");
        check(distance(a, b, a.size()), 2e-5, "DeltaNet, estado");
        for (auto &x : decay) x = .97f;
        if (bench) for (int rows : {44, 47}) timed(rows == 44 ? "DeltaNet 44 tokens" : "DeltaNet 47 tokens", 3. * rows * S * S, [&] { gated_delta(a.data(), kk.data(), q.data(), v.data(), decay.data(), beta.data(), rows, y.data(), S); });
    }
    {   // Atención frente a la fórmula, con longitudes que no son múltiplo de 4.
        const int d = 256, T = 243, rows = 47;
        const auto q = random(rows * d), k = random(T * d), v = random(T * d);
        std::vector<float> y(rows * d), want(rows * d), work(48 * (T + 3));
        for (int r = 0; r < rows; ++r) {
            std::vector<double> p(T);
            double sum = 0;
            for (int t = 0; t < T; ++t) sum += p[t] = std::exp(double(dot(&q[r * d], &k[t * d], d)) / 16);
            for (int i = 0; i < d; ++i) { double a = 0; for (int t = 0; t < T; ++t) a += p[t] / sum * v[t * d + i]; want[r * d + i] = float(a); }
        }
        attend(q.data(), rows, k.data(), v.data(), T, d, 1.f / 16, y.data(), d, work.data());
        check(distance(y, want, y.size()), 1e-5, "atención");
        if (bench) timed("atención 47x243", 2. * rows * T * d, [&] { attend(q.data(), rows, k.data(), v.data(), T, d, 1.f / 16, y.data(), d, work.data()); });
    }
    {
        auto x = random(4096), y = x, z = x;
        for (int i = 0; i < 4096; ++i) x[i] *= 12;
        y = x; silu(y.data(), 4096);
        for (int i = 0; i < 4096; ++i) z[i] = x[i] / (1 + std::exp(-x[i]));
        check(distance(y, z, 4096), 3e-5, "silu");
        auto e = random(2560), rest = e;
        for (int i : {3, 77, 900, 2559}) e[i] = rest[i] = 100 + i;
        int16_t dim[8]; float value[8];
        const float top = take_edges(e.data(), 2560, dim, value);
        std::sort(dim, dim + 4);
        float want = 0;
        for (int i = 0; i < 2560; ++i) if (rest[i] < 100) want = std::max(want, std::fabs(rest[i]));
        check(std::fabs(top - want) + (dim[0] != 3) + (dim[1] != 77) + (dim[2] != 900) + (dim[3] != 2559), 0, "extremos");
        if (bench) {
            timed("silu 4096", 4096, [&] { silu(y.data(), 4096); });
            auto n = random(2560), w = random(2560);
            timed("rms_norm 2560", 2560, [&] { rms_norm(e.data(), w.data(), n.data(), 2560, 1e-6f); });
            timed("extremos 2560", 2560, [&] { take_edges(n.data(), 2560, dim, value); });
            auto h = random((R + 3) * S), c = random(4 * S), o = random(R * S);
            const float *cw[4] = {&c[0], &c[S], &c[2 * S], &c[3 * S]};
            timed("conv4 48x128", 4. * R * S, [&] { conv4(h.data(), cw, R, S, o.data()); });
        }
    }
    if (bench) {    // con pesos fuera de caché, como en el modelo
        Shape s(2560, 18432);
        Unit u;
        pack(u, s, std::vector<float>(size_t(s.K) * s.N, .01f));
        Slot t;
        prepare(t, s);
        t.size = 1;
        auto x = random(size_t(kRows) * s.K);
        timed("quantize 4x2560", 4. * s.K, [&] { t.quantize(u, x.data(), 0, 4); });
        for (int m = 0; m < kRows; m += 4) t.quantize(u, &x[size_t(m) * s.K], m, 4);
        for (int m = 0; m < kRows; ++m) for (int e = 0; e < 4; ++e) t.dim[m][e] = int16_t(e * 37);
        const int n = 20;
        int at = 0;
        timed("producto 80x2560x64 (x20)", double(n) * kRows * s.K * kPanel, [&] { for (int i = 0; i < n; ++i) multiply(u, t, kRows, at++ % chunks(s)); });
        for (int i = 0; i < chunks(s); ++i) multiply(u, t, kRows, i);
        std::vector<float> y(size_t(kRows) * 256);
        timed("lectura 80x18432", double(kRows) * s.N, [&] { for (int c = 0; c < s.N; c += 256) t.read_rows(u, kRows, c, 256, y.data(), 256); });
    }
    return failures ? 1 : 0;
}
