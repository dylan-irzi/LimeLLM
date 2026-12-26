// Genera src/gemma4/typical.hpp: el tamaño típico de cada dimensión de K y V (ver memory.hpp).
//   typical MODELO.gguf TEXTO.txt... > typical.hpp        (512 tokens de cada texto)
#define EDGE_GEMMA_PROFILE
#include "../../src/gemma4/text.hpp"
#include <cstdio>
#include <iterator>
#include <map>
using namespace edge::gemma4;

struct Sum {
    std::vector<double> s;
    double n = 0;
    void add(const float *x, int d, float scale = 1) { s.resize(d); for (int i = 0; i < d; ++i) s[i] += double(x[i] * scale) * (x[i] * scale); ++n; }
    // Tamaño de cada dimensión respecto a la media. pairs: las posiciones giran i con i + d/2, van juntas.
    std::vector<double> size(bool pairs) const {
        std::vector<double> y(s);
        const size_t d = y.size(), h = d / 2;
        if (pairs) for (size_t i = 0; i < h; ++i) y[i] = y[i + h] = (y[i] + y[i + h]) / 2;
        double mean = 0;
        for (auto &v : y) { v = std::sqrt(v / n); mean += v / double(d); }
        for (auto &v : y) v = std::max(v / mean, .05);
        return y;
    }
};

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    Text lm(argv[1], 4, 600);
    const int own = lm.own_layers();
    std::map<const Kv *, Sum> q;
    std::vector<Sum> k(own), v(own);
    for (int l = 0; l < own; ++l) { Kv &kv = *lm.stack().list[l].write; kv.big_k.assign(kv.dim, 1.f); kv.big_v.assign(kv.dim, 1.f); }
    Attention::watch = [&](const Kv &kv, const float *x, int rows) { for (int r = 0; r < rows; ++r) q[&kv].add(x + size_t(r) * kv.dim, kv.dim); };
    for (int f = 2; f < argc; ++f) {
        std::ifstream file(argv[f], std::ios::binary);
        auto ids = lm.tokenizer().encode(std::string((std::istreambuf_iterator<char>(file)), {}), false);
        ids.insert(ids.begin(), lm.tokenizer().bos());
        if (ids.size() > 512) ids.resize(512);
        std::vector<Input> in(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) in[i].id = ids[i];
        lm.reset();
        lm.eval(in.data(), int(in.size()), int(std::min<size_t>(in.size(), 64)));
        for (int l = 0; l < own; ++l) {
            const Kv &kv = *lm.stack().list[l].write;
            const int d = kv.dim;
            std::vector<float> a(d), b(d);
            for (int n = 1; n < int(in.size()); ++n) {          // la primera, el inicio del texto, no se parece a ninguna
                for (int i = 0; i < d; ++i) {
                    a[i] = kv.k[size_t(n / 4) * 4 * d + i / 4 * 16 + n % 4 * 4 + i % 4];
                    b[i] = kv.v[size_t(n / kCell) * kCell * d + size_t(i / 16) * 16 * kCell + n % kCell / 4 * 64 + i % 16 * 4 + n % 4];
                }
                k[l].add(a.data(), d, kv.ks[n]);
                v[l].add(b.data(), d, kv.vs[n]);
            }
        }
    }
    std::printf("// Generado por benchmarks/gemma4/typical.cpp con Gemma 4 E2B. No editar.\n"
                "// Una fila por capa con KV propia: primero K, un carácter por pareja de dimensiones, y después V, uno por\n"
                "// dimensión. Cada carácter es 78 + 8 * log2(tamaño). Con otro modelo solo cambiaría el redondeo.\n"
                "// Al cambiar esta tabla hay que cambiar también la marca LIMEKV de text.hpp.\n"
                "#pragma once\n\nnamespace edge::gemma4 {\ninline const char *const kTypical[] = {\n");
    for (int l = 0; l < own; ++l) {
        const auto sk = k[l].size(true), sq = q[lm.stack().list[l].write].size(true), sv = v[l].size(false);
        std::string row;
        const auto put = [&](double x) { row += char(std::clamp(int(std::lrint(78 + 8 * std::log2(x))), 35, 126)); };
        // K entre su tamaño y Q por él dejaría a Q con lo que le quita a K. A medias pierden poco las dos.
        for (size_t i = 0; i < sk.size() / 2; ++i) put(std::pow(sk[i] / sq[i], .25));
        for (double x : sv) put(x);
        for (size_t i = 0; i < row.size(); i += 104) std::printf("    R\"~(%s)~\"%s\n", row.substr(i, 104).c_str(), i + 104 >= row.size() ? "," : "");
    }
    std::printf("};\n} // namespace edge::gemma4\n");
}
