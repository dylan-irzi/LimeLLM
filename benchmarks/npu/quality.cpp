// Fidelidad del prefill NPU frente a CPU con el mismo modelo y texto.
//   npu_quality MODELO TEXTO [tokens=1024] [bloque=128] [MiB=768]
// Pide logits en todas las posiciones. Las capas 15-34 siempre van en CPU, así
// que mide el efecto de las 15 capas aceleradas sobre KV y estados.
#include "accelerator.hpp"
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>
void edge_npu_enable(bool);

int main(int argc, char **argv) {
    if (argc < 3) { std::fprintf(stderr, "npu_quality MODELO TEXTO [tokens] [bloque] [MiB]\n"); return 2; }
    const int limit = argc > 3 ? std::atoi(argv[3]) : 1024, block = argc > 4 ? std::atoi(argv[4]) : 128;
    const uint64_t mib = argc > 5 ? std::atoi(argv[5]) : 768;
    llama_log_set([](ggml_log_level l, const char *t, void *) { if (l == GGML_LOG_LEVEL_ERROR) std::fputs(t, stderr); }, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const auto *vocab = llama_model_get_vocab(model);
    std::ifstream f(argv[2], std::ios::binary);
    const std::string text(std::istreambuf_iterator<char>(f), {});
    std::vector<llama_token> ids(text.size() + 8);
    int n = llama_tokenize(vocab, text.data(), text.size(), ids.data(), ids.size(), true, false);
    n = std::min(n, limit) / block * block;
    if (n < block) { std::fprintf(stderr, "texto corto\n"); return 1; }
    auto cp = llama_context_default_params();
    cp.n_ctx = n + block; cp.n_batch = cp.n_ubatch = block; cp.n_outputs_max = block;
    cp.n_threads = cp.n_threads_batch = std::getenv("THREADS") ? std::atoi(std::getenv("THREADS")) : 4;
    cp.type_k = cp.type_v = GGML_TYPE_Q8_0;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.swa_full = false;
    llama_context *ctx[2] = {llama_init_from_model(model, cp), llama_init_from_model(model, cp)};
    if (!ctx[0] || !ctx[1]) return 1;
    double nll[2]{}, kl = 0;
    int top = 0, count = 0;
    const int V = llama_vocab_n_tokens(vocab);
    {
        Accelerator npu(argv[1], block, mib << 20, false);
        std::vector<float> ref, lp[2] = {std::vector<float>(V), std::vector<float>(V)};
        for (int pos = 0; pos < n; pos += block) {
            for (int side = 0; side < 2; ++side) {
                edge_npu_enable(side == 1);
                auto batch = llama_batch_init(block, 0, 1);
                for (int i = 0; i < block; ++i) {
                    batch.token[i] = ids[pos + i]; batch.pos[i] = pos + i;
                    batch.n_seq_id[i] = 1; batch.seq_id[i][0] = 0; batch.logits[i] = 1;
                }
                batch.n_tokens = block;
                if (llama_decode(ctx[side], batch)) return 1;
                llama_batch_free(batch);
                if (!side) { const float *l = llama_get_logits(ctx[0]); ref.assign(l, l + size_t(block) * V); }
            }
            for (int i = 0; i < block && pos + i + 1 < n; ++i) {
                const float *l[2] = {&ref[size_t(i) * V], llama_get_logits(ctx[1]) + size_t(i) * V};
                int best[2];
                for (int s = 0; s < 2; ++s) {
                    best[s] = std::max_element(l[s], l[s] + V) - l[s];
                    double z = 0;
                    for (int v = 0; v < V; ++v) z += std::exp(double(l[s][v] - l[s][best[s]]));
                    const double lz = std::log(z) + l[s][best[s]];
                    for (int v = 0; v < V; ++v) lp[s][v] = l[s][v] - lz;
                    nll[s] -= lp[s][ids[pos + i + 1]];
                }
                for (int v = 0; v < V; ++v) kl += std::exp(double(lp[0][v])) * (lp[0][v] - lp[1][v]);
                top += best[0] == best[1];
                ++count;
            }
        }
        const auto s = npu.stats();
        std::printf("{\"test\":\"quality\",\"tokens\":%d,\"block\":%d,\"ppl_cpu\":%.4f,\"ppl_npu\":%.4f,\"kl\":%.6f,\"top1_agree\":%.4f,"
                    "\"npu_ops\":%llu,\"failures\":%llu,\"bytes\":%llu,\"prepare_us\":%llu,\"worst_l2\":%.5f}\n",
                    count, block, std::exp(nll[0] / count), std::exp(nll[1] / count), kl / count, double(top) / count,
                    (unsigned long long)s.used, (unsigned long long)s.failed, (unsigned long long)s.bytes,
                    (unsigned long long)s.prepare_us, s.worst_error);
    }
    for (auto *c : ctx) llama_free(c);
    llama_model_free(model);
}
