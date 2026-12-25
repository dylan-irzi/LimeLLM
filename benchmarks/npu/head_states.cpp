// Captura los estados que entran en la matriz de salida al responder peticiones reales.
//   head-states MODELO PETICIONES.txt SALIDA.f32 [tokens=100] [desde=0] [cuantas=todas]
// Una petición por línea, cuatro a la vez. SALIDA contiene filas de n_embd float32 y
// SALIDA.ids el token elegido con la matriz completa para cada fila (int32).
#include "accelerator.hpp"
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

struct Capture { std::vector<float> rows; int width = 0; };
static bool watch(ggml_tensor *t, bool ask, void *data) {
    const bool head = t->op == GGML_OP_MUL_MAT && !std::strcmp(t->src[0]->name, "token_embd.weight");
    if (ask) return head;
    if (!head) return true;
    auto &c = *static_cast<Capture *>(data);
    const auto *x = t->src[1];
    c.width = int(x->ne[0]);
    for (int64_t r = 0; r < x->ne[1]; ++r) {
        const auto *f = reinterpret_cast<const float *>(static_cast<const char *>(x->data) + r * x->nb[1]);
        c.rows.insert(c.rows.end(), f, f + c.width);
    }
    return true;
}

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    const int limit = argc > 4 ? std::atoi(argv[4]) : 100, from = argc > 5 ? std::atoi(argv[5]) : 0;
    const int count = argc > 6 ? std::atoi(argv[6]) : 1 << 30;
    constexpr int S = 4;
    std::vector<std::string> prompts;
    std::ifstream in(argv[2]);
    for (std::string l; std::getline(in, l);) if (!l.empty()) prompts.push_back(l);
    llama_log_set([](ggml_log_level l, const char *t, void *) { if (l == GGML_LOG_LEVEL_ERROR) std::fputs(t, stderr); }, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    auto *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const auto *vocab = llama_model_get_vocab(model);
    const int nv = llama_vocab_n_tokens(vocab);
    Capture cap;
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096; cp.n_batch = cp.n_ubatch = 128; cp.n_outputs_max = 16; cp.n_seq_max = S;
    cp.kv_unified = true;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.type_k = cp.type_v = GGML_TYPE_Q8_0;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.offload_kqv = cp.op_offload = false;
    cp.cb_eval = watch; cp.cb_eval_user_data = &cap;
    auto *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    Accelerator accel(argv[1], 128, 0, true);
    auto encode = [&](const std::string &s, bool special) {
        std::vector<llama_token> t(s.size() + 8);
        const int n = llama_tokenize(vocab, s.data(), int(s.size()), t.data(), int(t.size()), false, special);
        t.resize(n > 0 ? n : 0);
        return t;
    };
    std::ofstream out(argv[3], std::ios::binary), ids(std::string(argv[3]) + ".ids", std::ios::binary);
    size_t total = 0;
    const int end = int(std::min<size_t>(prompts.size(), size_t(from) + count));
    for (int p = from; p < end; p += S) {
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_token next[S];
        int pos[S], live[S], made[S]{};
        const int seqs = std::min(S, end - p);
        auto take = [&](const std::vector<int> &who) {
            if (cap.rows.size() != who.size() * size_t(cap.width)) { std::fprintf(stderr, "captura incompleta\n"); std::exit(1); }
            out.write(reinterpret_cast<const char *>(cap.rows.data()), cap.rows.size() * 4);
            cap.rows.clear();
            for (size_t i = 0; i < who.size(); ++i) {
                const float *x = llama_get_logits_ith(ctx, int(i) - int(who.size()));
                int32_t best = 0;
                for (int v = 1; v < nv; ++v) if (x[v] > x[best]) best = v;
                ids.write(reinterpret_cast<const char *>(&best), 4);
                next[who[i]] = best;
                live[who[i]] = !llama_vocab_is_eog(vocab, best) && ++made[who[i]] < limit;
                ++total;
            }
        };
        for (int s = 0; s < seqs; ++s) {
            std::vector<llama_token> t{llama_vocab_bos(vocab)};
            for (auto &part : {encode("<|turn>user\n", true), encode(prompts[p + s], false), encode("<turn|>\n<|turn>model\n", true)})
                t.insert(t.end(), part.begin(), part.end());
            if (t.size() > 128) t.erase(t.begin() + 60, t.end() - 60);
            auto b = llama_batch_init(int(t.size()), 0, 1);
            b.n_tokens = int(t.size());
            for (int i = 0; i < b.n_tokens; ++i) {
                b.token[i] = t[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = s; b.logits[i] = i + 1 == b.n_tokens;
            }
            if (llama_decode(ctx, b)) return 1;
            llama_synchronize(ctx);
            pos[s] = b.n_tokens;
            llama_batch_free(b);
            take({s});
        }
        for (;;) {
            auto b = llama_batch_init(S, 0, 1);
            std::vector<int> who;
            for (int s = 0; s < seqs; ++s) if (live[s]) {
                const int i = b.n_tokens++;
                b.token[i] = next[s]; b.pos[i] = pos[s]++; b.n_seq_id[i] = 1; b.seq_id[i][0] = s; b.logits[i] = 1;
                who.push_back(s);
            }
            if (who.empty()) { llama_batch_free(b); break; }
            if (llama_decode(ctx, b)) return 1;
            llama_synchronize(ctx);
            llama_batch_free(b);
            take(who);
        }
    }
    std::printf("{\"rows\":%zu,\"width\":%d}\n", total, cap.width);
    llama_free(ctx); llama_model_free(model);
}
