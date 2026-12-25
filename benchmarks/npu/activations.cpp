// Error de cada forma de pasar a INT8 las matrices de SenseNova-Decision, con activaciones reales.
// Uso: activations MODELO.gguf PETICION.json [capas, por defecto todas]
// Una muestra de columnas por matriz. Referencia: pesos del GGUF y activación en F32.
#include "../../src/decision.hpp"
#include "../../src/runtime.hpp"
#include "ggml-quants.h"
#include "ggml-backend.h"
#include "llama-ext.h"
#include <cstring>
#include <iterator>
#include <map>
#include <memory>
#include <thread>

namespace {
constexpr int kCols = 48;
const int kOut[] = {4, 8, 16};     // dimensiones extremas aparte: por token (sinP) o por bloque (bloqueP)
struct Error { double d = 0, n = 0, worst = 0; void add(double e, double r) { d += e; n += r; worst = std::max(worst, std::sqrt(e / std::max(r, 1e-30))); } };
std::map<std::string, std::map<std::string, Error>> table;
std::map<std::string, std::map<int, int>> outliers;     // dimensión -> veces entre las 4 mayores
int layers = 99;

void row(const ggml_tensor *w, int64_t n, float *out) {
    const void *src = static_cast<const char *>(w->data) + n * w->nb[1];
    if (w->type == GGML_TYPE_Q4_K) dequantize_row_q4_K(static_cast<const block_q4_K *>(src), out, w->ne[0]);
    else if (w->type == GGML_TYPE_Q6_K) dequantize_row_q6_K(static_cast<const block_q6_K *>(src), out, w->ne[0]);
}

void measure(const ggml_tensor *op) {
    const auto *w = op->src[0], *x = op->src[1];
    const int K = w->ne[0], M = std::min<int64_t>(x->ne[1], 128);
    std::string name = w->name;
    const int layer = std::atoi(name.c_str() + 4);
    if (name.rfind("blk.", 0) || layer >= layers || (w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q6_K)) return;
    name = name.substr(name.find('.', 4) + 1);
    std::vector<float> f(size_t(kCols) * K), q(f.size());
    std::vector<float> s(kCols);
    for (int j = 0; j < kCols; ++j) {
        row(w, w->ne[1] * j / kCols, &f[size_t(j) * K]);
        float top = 0;
        for (int k = 0; k < K; ++k) top = std::max(top, std::fabs(f[size_t(j) * K + k]));
        s[j] = top / 127;
        for (int k = 0; k < K; ++k) q[size_t(j) * K + k] = std::nearbyint(f[size_t(j) * K + k] / s[j]) * s[j];
    }
    // Dimensiones extremas del bloque: las de mayor valor frente a la media cuadrática de su fila.
    std::vector<float> peak(K, 0);
    for (int m = 0; m < M; ++m) {
        const float *v = reinterpret_cast<const float *>(static_cast<const char *>(x->data) + (x->ne[1] - 1 - m) * x->nb[1]);
        double e = 0;
        for (int k = 0; k < K; ++k) e += double(v[k]) * v[k];
        for (int k = 0; k < K; ++k) peak[k] = std::max(peak[k], std::fabs(v[k]) / float(std::sqrt(e / K) + 1e-30));
    }
    std::vector<int> common(K);
    for (int k = 0; k < K; ++k) common[k] = k;
    std::partial_sort(common.begin(), common.begin() + 17, common.end(), [&](int a, int b) { return peak[a] > peak[b]; });
    struct Local { std::map<std::string, std::pair<double, double>> e; std::map<int, int> dims; };
    std::vector<Local> part(4);
    std::vector<std::thread> pool;
    for (int t = 0; t < 4; ++t) pool.emplace_back([&, t] {
        std::vector<float> one(K), two(K), rest(K);
        std::vector<int> order(K);
        for (int m = t; m < M; m += 4) {
            const float *v = reinterpret_cast<const float *>(static_cast<const char *>(x->data) + (x->ne[1] - 1 - m) * x->nb[1]);  // últimos tokens
            for (int k = 0; k < K; ++k) order[k] = k;
            std::partial_sort(order.begin(), order.begin() + 17, order.end(), [&](int a, int b) { return std::fabs(v[a]) > std::fabs(v[b]); });
            for (int i = 0; i < 4; ++i) ++part[t].dims[order[i]];
            auto score = [&](const char *what, const float *a, const float *b, const int *skip, int skips) {     // a: activación, b: pesos
                double d = 0, n = 0;
                for (int j = 0; j < kCols; ++j) {
                    double ref = 0, got = 0;
                    const float *fw = &f[size_t(j) * K], *bw = b + size_t(j) * K;
                    for (int k = 0; k < K; ++k) { ref += double(v[k]) * fw[k]; got += double(a[k]) * bw[k]; }
                    for (int i = 0; i < skips; ++i) got += double(v[skip[i]]) * bw[skip[i]];
                    d += (got - ref) * (got - ref); n += ref * ref;
                }
                auto &e = part[t].e[what];
                e.first += d; e.second += n;
            };
            score("pesos", v, q.data(), nullptr, 0);
            const float sa = std::fabs(v[order[0]]) / 127;
            for (int k = 0; k < K; ++k) { const float a = std::nearbyint(v[k] / sa); one[k] = a * sa; two[k] = (a + std::nearbyint((v[k] / sa - a) * 254) / 254) * sa; }
            score("una", one.data(), q.data(), nullptr, 0);
            score("dos", two.data(), q.data(), nullptr, 0);
            for (int p : kOut) {
                const float sp = std::fabs(v[order[p]]) / 127;
                for (int k = 0; k < K; ++k) rest[k] = std::nearbyint(v[k] / sp) * sp;
                for (int i = 0; i < p; ++i) rest[order[i]] = 0;
                score(("sin" + std::to_string(p)).c_str(), rest.data(), q.data(), order.data(), p);
                std::copy(v, v + K, rest.begin());
                for (int i = 0; i < p; ++i) rest[common[i]] = 0;
                float top = 0;
                for (float r : rest) top = std::max(top, std::fabs(r));
                for (float &r : rest) r = std::nearbyint(r / top * 127) * top / 127;
                score(("bloque" + std::to_string(p)).c_str(), rest.data(), q.data(), common.data(), p);
            }
            for (int b = 0; b < K; b += 256) {      // lo que hace ggml con Q4_K
                float top = 0;
                for (int k = b; k < b + 256; ++k) top = std::max(top, std::fabs(v[k]));
                for (int k = b; k < b + 256; ++k) one[k] = top ? std::nearbyint(v[k] / top * 127) * top / 127 : 0;
            }
            score("ggml", one.data(), f.data(), nullptr, 0);
        }
    });
    for (auto &t : pool) t.join();
    std::map<std::string, std::pair<double, double>> sum;
    for (auto &p : part) {
        for (auto &e : p.e) { sum[e.first].first += e.second.first; sum[e.first].second += e.second.second; }
        for (auto &d : p.dims) outliers[name][d.first] += d.second;
    }
    for (auto &e : sum) table[name][e.first].add(e.second.first, e.second.second);
}
bool watch(ggml_tensor *op, bool ask, void *) {
    const bool mine = op->op == GGML_OP_MUL_MAT && op->src[1]->type == GGML_TYPE_F32;
    if (ask) return mine;
    if (mine) measure(op);
    return true;
}
} // namespace

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    if (argc > 3) layers = std::atoi(argv[3]);
    edge::Backend runtime;
    auto mp = llama_model_default_params();
    mp.use_extra_bufts = false;     // los pesos deben estar en el formato del GGUF
    mp.n_gpu_layers = 0;
    auto *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    std::vector<std::string> labels;
    for (uint32_t i = 0; i < llama_model_n_cls_out(model); ++i) labels.push_back(llama_model_cls_label(model, i));
    std::ifstream f(argv[2], std::ios::binary);
    const auto request = edge::decision::json::parse(std::string(std::istreambuf_iterator<char>(f), {}));
    const auto q = edge::decision::parse(request, labels.size()).front();
    const auto text = edge::decision::Template(llama_model_chat_template(model, "systemone")).render(request.at("state"), q, labels);
    const auto *v = llama_model_get_vocab(model);
    std::vector<llama_token> ids(-llama_tokenize(v, text.data(), text.size(), nullptr, 0, false, true));
    llama_tokenize(v, text.data(), text.size(), ids.data(), ids.size(), false, true);
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = cp.n_outputs_max = (ids.size() + 255) / 256 * 256;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.embeddings = true;
    cp.cb_eval = watch;
    auto *ctx = llama_init_from_model(model, cp);
    auto *batch = llama_batch_ext_init(ctx);
    for (size_t i = 0; i < ids.size(); ++i) {
        const llama_pos pos = i;
        const int r = llama_batch_ext_add_token(batch, 0, ids[i]);
        llama_batch_ext_set_pos(batch, r, &pos);
        llama_batch_ext_set_output_embd(batch, r, true);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) return 1;
    std::printf("%s\n", edge::decision::answer(q, llama_get_embeddings_seq(ctx, 0)).dump().c_str());
    std::printf("%-22s", "error L2 medio/peor %");
    for (auto &c : table.begin()->second) std::printf("%14s", c.first.c_str());
    for (auto &r : table) {
        std::printf("\n%-22s", r.first.c_str());
        for (auto &c : r.second) std::printf("   %5.2f/%5.2f", 100 * std::sqrt(c.second.d / c.second.n), 100 * c.second.worst);
    }
    std::printf("\n");
    for (auto &o : outliers) {
        std::vector<std::pair<int, int>> top;
        for (auto &d : o.second) top.push_back({d.second, d.first});
        std::sort(top.rbegin(), top.rend());
        std::printf("%s: %zu dimensiones distintas;", o.first.c_str(), top.size());
        for (size_t i = 0; i < std::min<size_t>(8, top.size()); ++i) std::printf(" %d x%d", top[i].second, top[i].first);
        std::printf("\n");
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
}
