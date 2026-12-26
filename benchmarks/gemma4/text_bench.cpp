// Tiempo por lote y por fase del texto propio de Gemma 4. Compilar con -DEDGE_GEMMA_PROFILE.
//   text_bench MODELO.gguf [CONTEXTO] [HILOS] [CABEZA.bin] [LOTES, p. ej. 1,2,4,8]
#define EDGE_GEMMA_PROFILE
#include "../../src/gemma4/text.hpp"
#include <chrono>
#include <cstdio>
#include <sstream>
using namespace edge::gemma4;
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point a) { return std::chrono::duration<double, std::milli>(Clock::now() - a).count(); }

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    const int context = argc > 2 ? std::atoi(argv[2]) : 32, threads = argc > 3 ? std::atoi(argv[3]) : 4;
    auto t = Clock::now();
    Text lm(argv[1], threads, context + 64);
    std::printf("carga %.0f ms\n", ms(t));
    std::unique_ptr<edge::FastHead> head;
    if (argc > 4 && argv[4][0]) { head = std::make_unique<edge::FastHead>(argv[4]); lm.use_head(head.get()); }
    std::vector<Input> in(context);
    for (int i = 0; i < context; ++i) in[i].id = 1000 + i * 7919 % 100000;
    auto show = [&](const char *name, int n, double total, double pick) {
        const char *names[] = {"qkv", "rope+kv", "atención", "salida", "gate+up", "gelu", "down", "ple"};
        std::printf("%s: %.1f ms, elegir %.1f |", name, total / n, pick / n);
        for (int i = 0; i < 8; ++i) { std::printf(" %s %.1f", names[i], lm.phases()[i] / n); lm.phases()[i] = 0; }
        std::printf("\n");
    };
    t = Clock::now();
    lm.eval(in.data(), context, 1);
    const double all = ms(t);
    std::printf("lectura %d tokens: %.1f tok/s\n", context, context * 1000 / all);
    show("lectura", 1, all, 0);
    std::stringstream list(argc > 5 ? argv[5] : "1,2,3,4,8");
    for (std::string s; std::getline(list, s, ',');) {
        const int m = std::atoi(s.c_str()), reps = 12;
        double total = 0, pick = 0;
        std::vector<int32_t> out(m), expect(m, -1);
        for (int r = 0; r < reps; ++r) {
            t = Clock::now();
            lm.eval(in.data(), m, m);
            total += ms(t);
            t = Clock::now();
            lm.choose(1, expect.data(), out.data());
            pick += ms(t);
            lm.rewind(context);
        }
        show(("lote " + s).c_str(), reps, total, pick);
    }
}
