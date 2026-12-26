// Atención global de la lectura (src/gemma4/npu_attention.hpp) con una KV al azar, sin modelo: frente a la
// fórmula, y con los mismos bits en la NPU, en la CPU y se corte como se corte el texto.
// Con FAKE_RKNN_FAIL=N o FAKE_RKNN_CORRUPT=N (tests/npu/fake_rknn.cpp) debe detectarlo y seguir en la CPU.
#include "gemma4/npu_attention.hpp"
#include <cstdio>
#include <random>
using namespace edge::gemma4;

static int failures = 0;
static void check(bool ok, const std::string &what) { std::printf("%-78s %s\n", what.c_str(), ok ? "bien" : "FALLA"); failures += !ok; }

int main() {
    constexpr int d = 512, heads = 8, M = 80;
    const int64_t p0 = 4 * kOld - 37, total = p0 + M;             // el bloque 3 acaba en mitad de las filas
    std::mt19937 rng(3);
    std::normal_distribution<float> normal;
    Kv kv;
    kv.create(d, total, false);
    std::vector<float> keys(size_t(total) * d), values(keys.size()), q(size_t(M) * heads * d);
    for (auto &x : keys) x = normal(rng) * .15f;
    for (auto &x : values) x = normal(rng);
    for (auto &x : q) x = normal(rng);
    // Una clave que domina, como el inicio del texto: las demás pesan poco pero cuentan.
    for (int r = 0; r < M * heads; r += 3) for (int c = 0; c < d; ++c) q[size_t(r) * d + c] += keys[size_t(r % 7) * d + c] * 2;
    for (int64_t p = 0; p < total; ++p) kv.set(p, &keys[size_t(p) * d], &values[size_t(p) * d]);
    std::vector<int8_t> asked(q.size());
    std::vector<float> scale(size_t(M) * heads);
    for (int r = 0; r < M * heads; ++r) scale[r] = kv.ask(&q[size_t(r) * d], &asked[size_t(r) * d]);

    int failed = 0;
    bool right = true;
    Pool pool(4);
    const auto read = [&](OldAttention &old, std::vector<int> cuts) {
        std::vector<float> out(q.size());
        cuts.push_back(M);
        int at = 0, turn = 0;
        for (const int to : cuts) {
            const int rows = (to - at) * heads;
            edge::qwen35::Slot s;
            s.index = turn++ % 2;
            s.size = to - at > edge::qwen35::kSizes[0];
            const int8_t *x = &asked[size_t(at) * heads * d];
            float *y = &out[size_t(at) * heads * d];
            Attention::rows({kv, x, &scale[size_t(at) * heads], heads, p0 + at, 1, kOld}, 0, rows, y, d, old.top(s), old.sum(s));
            const int blocks = int((p0 + to - 1) / kOld);
            old.begin(s, 0, blocks, to - at);
            for (int r = 0; r < rows; r += 64) old.ask(s, kv, x, &scale[size_t(at) * heads], r, std::min(r + 64, rows), r / 64);
            const auto product = [&] {
                bool ok = old.device() && !failed;
#ifdef EDGE_NPU2
                for (int c = 0; ok && c < edge::qwen35::kCores; ++c) ok = old.run(s, c);
#endif
                if (ok && old.exact(s)) return;
                failed += old.device();
                pool.split(old.chunks(s), 1, [&](int64_t a, int64_t b) { for (int64_t i = a; i < b; ++i) old.multiply(s, int(i)); });
                right = right && old.exact(s);
            };
            for (bool more = true; more;) {
                product();
                for (int r = 0; r < rows; r += 64) old.soften(s, p0 + at, r, std::min(r + 64, rows));
                old.weights_ready(s);
                product();
                for (int r = 0; r < rows; r += 64) old.join(s, r, std::min(r + 64, rows), y);
                more = old.next(s);
            }
            Attention::finish(kv, rows, old.sum(s), y, d);
            at = to;
        }
        return out;
    };
    OldAttention npu, cpu;
    npu.prepare(2, 1, 4, 4, true);
    cpu.prepare(2, 1, 4, 4, false);
    const auto base = read(cpu, {});
    double worst = 0;
    for (int r = 0; r < M * heads; r += 7) {
        const int64_t p = p0 + r / heads;
        std::vector<double> s(size_t(p) + 1), y(d);
        double top = -1e30, sum = 0;
        for (int64_t k = 0; k <= p; ++k) { double x = 0; for (int c = 0; c < d; ++c) x += double(q[size_t(r) * d + c]) * keys[size_t(k) * d + c]; top = std::max(top, s[k] = x); }
        for (int64_t k = 0; k <= p; ++k) { const double e = std::exp(s[k] - top); sum += e; for (int c = 0; c < d; ++c) y[c] += e * values[size_t(k) * d + c]; }
        for (int c = 0; c < d; ++c) worst = std::max(worst, std::fabs(y[c] / sum - base[size_t(r) * d + c]));
    }
    check(worst < .1, "coincide con la fórmula; error máximo " + std::to_string(worst));
    check(read(cpu, {30}) == base, "cortar el texto por otro sitio da los mismos bits");
    const bool broken = std::getenv("FAKE_RKNN_FAIL") || std::getenv("FAKE_RKNN_CORRUPT");
    if (npu.device()) {
        const bool same = read(npu, {}) == base && read(npu, {30}) == base;
        check(same && !failed == !broken, broken ? "detecta el fallo de la NPU y la CPU da los mismos bits" : "la NPU da los mismos bits");
    } else std::printf("sin NPU\n");
    // Una KV cambiada se vuelve a copiar.
    for (int c = 0; c < d; ++c) values[size_t(3) * d + c] += 5;
    kv.set_value(3, &values[size_t(3) * d]);
    npu.prepare(2, 1, 4, 4, true);
    cpu.prepare(2, 1, 4, 4, false);
    const auto changed = read(cpu, {});
    check(changed != base && read(npu, {}) == changed, "tras cambiar la KV se usa la nueva");
    check(right, "la CPU hace los productos exactos");
    std::printf(failures ? "FALLA\n" : "todo bien\n");
    return failures != 0;
}
