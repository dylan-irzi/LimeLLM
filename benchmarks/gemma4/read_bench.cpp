// Lectura de un texto con NPU y CPU (src/gemma4/reader.hpp): velocidad y parecido con la CPU sola.
//   read_bench MODELO.gguf TEXTO.txt TOKENS [MiB de NPU, 1024] [comparar, 0] [repeticiones, 1]
// comparar: tokens en los que se comparan los logits de las dos lecturas (KL, token más probable y
// perplejidad). Con EDGE_NPU_PROFILE=1 escribe el tiempo por etapa.
#include "../../src/gemma4/reader.hpp"
#include <cstdio>
#include <iterator>
using namespace edge::gemma4;
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    const int most = std::atoi(argv[3]), mib = argc > 4 ? std::atoi(argv[4]) : 1024, compare = argc > 5 ? std::atoi(argv[5]) : 0, reps = argc > 6 ? std::atoi(argv[6]) : 1;
    auto t = Clock::now();
    Text lm(argv[1], 4, most + 64);
    std::printf("carga del texto %.0f ms\n", ms(t));
    t = Clock::now();
    auto reader = std::make_unique<Reader>(argv[1], lm, 4, uint64_t(mib) << 20);
    std::printf("carga de la lectura %.0f ms, NPU %.0f MiB, CPU %.0f MiB\n", ms(t), reader->stats().npu_bytes / 1048576., reader->stats().cpu_bytes / 1048576.);
    std::ifstream f(argv[2], std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(f)), {});
    std::vector<int32_t> ids{lm.tokenizer().bos()};
    while (int(ids.size()) < most) { const auto more = lm.tokenizer().encode(text, false); if (more.empty()) return 2; ids.insert(ids.end(), more.begin(), more.end()); }
    ids.resize(most);
    std::vector<Input> in(most);
    for (int i = 0; i < most; ++i) in[i].id = ids[i];
    for (int r = 0; r < reps; ++r) {
        lm.reset();
        lm.use_front(reader.get());
        const auto was = reader->stats();
        t = Clock::now();
        lm.eval(in.data(), most, 1);
        const double all = ms(t);
        const auto s = reader->stats();
        std::printf("%d tokens: %.0f ms, %.0f tok/s, NPU ocupada %.0f %%, espera de la CPU %.0f %%, productos %llu en NPU y %llu en CPU, fallos %llu\n", most, all, most * 1000 / all,
                    (s.npu_ms - was.npu_ms) * 100 / all, (s.idle_ms - was.idle_ms) * 25 / all, (unsigned long long)(s.npu_jobs - was.npu_jobs), (unsigned long long)(s.cpu_jobs - was.cpu_jobs), (unsigned long long)s.failed);
        std::fflush(stdout);
    }
    if (compare) {
        const int n = std::min(most, compare), step = std::max(1, n / 128), E = int(lm.n_embd()), V = int(lm.vocab());
        std::vector<float> h[2], l[2];
        for (int side = 0; side < 2; ++side) {
            lm.reset();
            lm.use_front(side ? reader.get() : nullptr);
            for (int a = 0; a < n; a += 512) { const int m = std::min(512, n - a); lm.eval(&in[a], m, m); h[side].insert(h[side].end(), lm.hidden(0), lm.hidden(0) + size_t(m) * E); }
        }
        double kl = 0, loss[2]{};
        int same = 0, count = 0;
        for (int i = 0; i + 1 < n; i += step, ++count) {
            int best[2];
            for (int side = 0; side < 2; ++side) {
                auto &x = l[side];
                lm.logits(&h[side][size_t(i) * E], x);
                best[side] = int(std::max_element(x.begin(), x.end()) - x.begin());
                const float top = x[best[side]];
                double z = 0;
                for (float v : x) z += std::exp(double(v - top));
                for (auto &v : x) v -= top + float(std::log(z));
                loss[side] -= x[ids[i + 1]];
            }
            for (int v = 0; v < V; ++v) kl += std::exp(double(l[0][v])) * (l[0][v] - l[1][v]);
            same += best[0] == best[1];
        }
        std::printf("CPU y NPU en %d tokens: KL %.5f, mismo token %.1f %%, perplejidad %.3f y %.3f\n", count, kl / count, same * 100. / count, std::exp(loss[0] / count), std::exp(loss[1] / count));
    }
}
