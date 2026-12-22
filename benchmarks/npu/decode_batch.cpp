// Coste de decodificar N tokens juntos frente a uno. Acota la generación especulativa.
//   decode-batch MODELO [vueltas=8] [KV.bin ctx]
// Pide logits en cada posición, como al verificar un borrador. También mide la
// lectura secuencial de DRAM con cuatro hilos.
#include "accelerator.hpp"
#include "llama.h"
#include <algorithm>
#include <arm_neon.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

void edge_npu_kv_changed();
using Clock = std::chrono::steady_clock;
static double since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

static double read_gbs() {
    const size_t part = size_t(256) << 20;
    std::vector<uint8_t> mem(part * 4, 1);
    double best = 0;
    for (int r = 0; r < 5; ++r) {
        uint64_t sums[4 * 8]{};
        const auto t = Clock::now();
        std::vector<std::thread> pool;
        for (int k = 0; k < 4; ++k) pool.emplace_back([&, k] {
            const uint8_t *p = mem.data() + part * k;
            uint8x16_t a = vdupq_n_u8(0), b = a, c = a, d = a;
            for (size_t i = 0; i < part; i += 64) {
                a = veorq_u8(a, vld1q_u8(p + i)); b = veorq_u8(b, vld1q_u8(p + i + 16));
                c = veorq_u8(c, vld1q_u8(p + i + 32)); d = veorq_u8(d, vld1q_u8(p + i + 48));
            }
            sums[k * 8] = vaddvq_u8(veorq_u8(veorq_u8(a, b), veorq_u8(c, d)));
        });
        for (auto &t : pool) t.join();
        const double ms = since(t);
        volatile uint64_t keep = sums[0] + sums[8] + sums[16] + sums[24]; (void)keep;
        best = std::max(best, double(part) * 4 / 1e6 / ms);
    }
    return best;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    const int rounds = argc > 2 ? std::atoi(argv[2]) : 8;
    const char *kv = argc > 4 ? argv[3] : nullptr;
    const double gbs = read_gbs();
    llama_log_set([](ggml_log_level l, const char *t, void *) { if (l == GGML_LOG_LEVEL_ERROR) std::fputs(t, stderr); }, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = kv ? std::atoi(argv[4]) : 2048;
    cp.n_batch = cp.n_ubatch = 128; cp.n_outputs_max = 16; cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.type_k = cp.type_v = GGML_TYPE_Q8_0;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.swa_full = cp.offload_kqv = cp.op_offload = false;
    auto *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    // Sin él no se activa la atención propia y se mediría la de llama.cpp.
    Accelerator accel(argv[1], 128, 0, true);
    int pos = 0;
    if (kv) {
        std::vector<llama_token> ids(cp.n_ctx);
        size_t n = 0;
        if (!llama_state_seq_load_file(ctx, kv, 0, ids.data(), ids.size(), &n)) return 1;
        edge_npu_kv_changed();
        pos = int(n) - 1;                       // la primera cifra identifica el modelo
    }
    const int sizes[] = {1, 2, 3, 4, 5, 8};
    std::vector<double> took[6];
    for (int r = -1; r < rounds; ++r) for (int s = 0; s < 6; ++s) {
        auto b = llama_batch_init(8, 0, 1);
        b.n_tokens = sizes[s];
        for (int i = 0; i < b.n_tokens; ++i) {
            b.token[i] = 1000 + (pos * 7919) % 50000; b.pos[i] = pos++;
            b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1;
        }
        const auto t = Clock::now();
        if (llama_decode(ctx, b)) return 1;
        llama_synchronize(ctx);
        if (r >= 0) took[s].push_back(since(t));
        llama_batch_free(b);
    }
    std::printf("{\"test\":\"decode_batch\",\"start\":%d,\"read_gbs\":%.1f", pos - (rounds + 1) * 23, gbs);
    for (int s = 0; s < 6; ++s) {
        std::sort(took[s].begin(), took[s].end());
        std::printf(",\"ms_%d\":%.1f", sizes[s], took[s][took[s].size() / 2]);
    }
    std::puts("}");
    llama_free(ctx); llama_model_free(model);
}
