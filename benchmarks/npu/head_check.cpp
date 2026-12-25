// Contrasta la cabeza rápida con la matriz completa en estados reales.
//   head-check MODELO CABEZA.bin ESTADOS.f32 [z] [candidatos]
// ESTADOS.f32.ids lleva el token elegido por el motor con la matriz completa.
#include "fast_head.hpp"
#include "gguf.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <pthread.h>
#include <thread>

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    edge::FastHead h(argv[2]);
    if (argc > 4) h.z = std::atof(argv[4]);
    if (argc > 5) h.keep = std::atoi(argv[5]);
    auto *g = gguf_init_from_file(argv[1], {true, nullptr});
    const auto id = g ? gguf_find_tensor(g, "token_embd.weight") : -1;
    const int fd = open(argv[1], O_RDONLY);
    if (id < 0 || fd < 0) return 1;
    const size_t from = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id), size = lseek(fd, 0, SEEK_END);
    auto *file = static_cast<const uint8_t *>(mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0));
    if (file == MAP_FAILED) return 1;
    const uint8_t *weights = file + from;
    const size_t stride = size_t(h.width()) / 32 * 34;
    if (!h.matches(weights, stride)) { std::puts("la cabeza es de otro modelo"); return 1; }
    std::ifstream f(argv[3], std::ios::binary | std::ios::ate), fi(std::string(argv[3]) + ".ids", std::ios::binary);
    const int rows = int(size_t(f.tellg()) / 4 / h.width());
    std::vector<float> x(size_t(rows) * h.width()), out(h.tokens());
    std::vector<int32_t> want(rows);
    f.seekg(0); f.read(reinterpret_cast<char *>(x.data()), x.size() * 4);
    fi.read(reinterpret_cast<char *>(want.data()), rows * 4);
    if (!f || !fi || !rows) return 1;
    constexpr int T = 4;
    pthread_barrier_t wait;
    pthread_barrier_init(&wait, nullptr, T);
    int wrong = 0;
    double ms[4]{};
    auto body = [&](int ith) {
        bool sure = false;
        static bool shared;
        for (int at = 0; at < rows; ++at) {
            auto t = std::chrono::steady_clock::now();
            auto lap = [&](int k) {
                pthread_barrier_wait(&wait);
                const auto now = std::chrono::steady_clock::now();
                if (!ith) ms[k] += std::chrono::duration<double, std::milli>(now - t).count();
                t = now;
            };
            if (!ith) h.begin(&x[size_t(at) * h.width()], T);
            pthread_barrier_wait(&wait);
            h.turn(ith, T);
            pthread_barrier_wait(&wait);
            if (!ith) h.tables();
            lap(0);
            h.scan(ith, T);
            lap(1);
            if (!ith) shared = h.merge(weights, stride);
            pthread_barrier_wait(&wait);
            sure = shared;
            lap(2);
            if (!sure) continue;        // el motor usaría la matriz completa
            std::fill(out.begin() + out.size() * ith / T, out.begin() + out.size() * (ith + 1) / T, -std::numeric_limits<float>::infinity());
            pthread_barrier_wait(&wait);
            h.refine(weights, stride, ith, T, out.data());
            lap(3);
            if (!ith && std::max_element(out.begin(), out.end()) - out.begin() != want[at]) ++wrong;
            pthread_barrier_wait(&wait);
        }
    };
    std::vector<std::thread> pool;
    for (int i = 1; i < T; ++i) pool.emplace_back(body, i);
    body(0);
    for (auto &t : pool) t.join();
    const double n = rows;
    std::printf("{\"states\":%d,\"z\":%g,\"keep\":%d,\"wrong\":%d,\"fallback_pct\":%.2f,\"candidates\":%.1f,"
                "\"ms\":{\"tables\":%.2f,\"scan\":%.2f,\"merge\":%.2f,\"refine\":%.2f}}\n", rows, h.z, h.keep, wrong,
                100. * h.fallbacks / n, double(h.refined) / rows, ms[0] / n, ms[1] / n, ms[2] / n, ms[3] / n);
}
