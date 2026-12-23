#pragma once
// Generación especulativa con el borrador oficial de Gemma 4 (4 capas, 78 M).
// El borrador lee la KV del modelo grande y no escribe en ella. Cada propuesta
// la confirma el modelo grande: el texto es el que él elegiría.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef EDGE_NPU2
#include "../backends/rknn/draft_head.hpp"
#include "gguf.h"
void edge_draft_head(edge::DraftHead *);
#endif

namespace edge {
// Elección voraz sin la copia de candidatos de llama_sampler_sample. margin es
// la ventaja sobre el segundo.
inline llama_token pick(llama_context *ctx, int row, float *margin = nullptr) {
    const float *x = llama_get_logits_ith(ctx, row);
    if (!x) throw std::runtime_error("Faltan logits");
    const int n = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    constexpr int W = 64;
    float best = -INFINITY, second = -INFINITY;
    int at = 0;
    for (int i = 0; i < n; i += W) {
        const int m = std::min(W, n - i);
        float top = -INFINITY;
        for (int j = 0; j < m; ++j) top = x[i + j] > top ? x[i + j] : top;
        if (top > second) for (int j = 0; j < m; ++j) {
            const float v = x[i + j];
            if (v > best) { second = best; best = v; at = i + j; }
            else if (v > second) second = v;
        }
    }
    if (!std::isfinite(best)) throw std::runtime_error("Logits inválidos");
    if (margin) *margin = best - second;
    return at;
}

class Draft {
public:
    Draft(const std::string &file, llama_context *target, const llama_context_params &like) : target(target) {
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.use_extra_bufts = false;     // la cabeza por grupos lee filas sin reempaquetar
        model.reset(llama_model_load_from_file(file.c_str(), mp));
        if (!model) throw std::runtime_error("No se pudo cargar el borrador " + file);
        char arch[40]{};
        llama_model_meta_val_str(model.get(), "general.architecture", arch, sizeof arch);
        width = llama_model_n_embd_nextn(model.get());
        const auto *big = llama_get_model(target);
        if (std::string(arch) != "gemma4-assistant" || width != llama_model_n_embd_nextn(big) ||
            llama_vocab_n_tokens(llama_model_get_vocab(model.get())) != llama_vocab_n_tokens(llama_model_get_vocab(big)))
            throw std::runtime_error("El borrador no corresponde a Gemma 4 E2B");
        auto cp = like;
        cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cp.ctx_other = target;
        cp.n_batch = cp.n_ubatch = 32;
        cp.n_outputs_max = 1;
        context.reset(llama_init_from_model(model.get(), cp));
        if (!context) throw std::runtime_error("No se pudo crear el contexto del borrador");
        batch.reset(llama_batch_ext_init(context.get()));
        if (!batch) throw std::runtime_error("Fallo al inicializar el borrador");
        llama_set_embeddings_nextn(target, true, true);
        llama_set_embeddings_nextn(context.get(), true, true);
        state.resize(width);
#ifdef EDGE_NPU2
        read_head(file);
#endif
    }
#ifdef EDGE_NPU2
    ~Draft() { edge_draft_head(nullptr); }
#endif
    Draft(const Draft &) = delete;
    Draft &operator=(const Draft &) = delete;
    // Estado del modelo grande tras el último token confirmado (índice en su lote).
    void observe(int row) { copy(llama_get_embeddings_nextn_ith(target, row)); }
    // Propone n tokens después de id, que ocupa la posición pos y aún no está en la KV.
    // Si duda en el primero no propone nada: verificar cuatro filas cuesta entre 1,2 y
    // 1,9 veces lo que una, y con poca ventaja solo acierta una de cada cinco.
    void propose(llama_token id, llama_pos pos, int n, std::vector<llama_token> &out) {
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) {
            llama_batch_ext_clear(batch.get());
            const int ix = llama_batch_ext_add_token(batch.get(), 0, id);
            // Con KV compartida todas las propuestas usan la misma posición.
            if (ix < 0 || !llama_batch_ext_set_pos(batch.get(), ix, &pos) ||
                !llama_batch_ext_set_embd_state(batch.get(), ix, {state.data(), 1, size_t(width)}) ||
                !llama_batch_ext_set_output_logits(batch.get(), ix, true) ||
                llama_process(context.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()))
                throw std::runtime_error("Falló el borrador");
            float margin;
            id = pick(context.get(), ix, &margin);
            ++proposed;
            if (!i && margin < (sure >= 0 ? sure : 1 + pos / 12000.f)) break;
            copy(llama_get_embeddings_nextn_ith(context.get(), ix));
            out.push_back(id);
        }
        ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }
    float sure = -1;     // ventaja mínima en logits; negativa: según la posición
    int proposed = 0, accepted = 0, steps = 0;
    double ms = 0;

private:
    template <auto F> struct Free { template <class T> void operator()(T *p) const { F(p); } };
#ifdef EDGE_NPU2
    // Sin estos metadatos se evalúa el vocabulario completo.
    void read_head(const std::string &file) {
        std::unique_ptr<gguf_context, Free<gguf_free>> g(gguf_init_from_file(file.c_str(), {true, nullptr}));
        const int64_t c = g ? gguf_find_key(g.get(), "edgecore.draft.centroids") : -1;
        const int64_t o = g ? gguf_find_key(g.get(), "edgecore.draft.order") : -1;
        if (c < 0 || o < 0) return;
        if (gguf_get_arr_type(g.get(), c) != GGUF_TYPE_FLOAT32 || gguf_get_arr_type(g.get(), o) != GGUF_TYPE_INT32)
            throw std::runtime_error("Grupos del borrador inválidos");
        const auto *x = static_cast<const float *>(gguf_get_arr_data(g.get(), c));
        const auto *i = static_cast<const int32_t *>(gguf_get_arr_data(g.get(), o));
        head.centroids.assign(x, x + gguf_get_arr_n(g.get(), c));
        head.order.assign(i, i + gguf_get_arr_n(g.get(), o));
        head.width = llama_model_n_embd(model.get());
        head.clusters = int(head.centroids.size()) / head.width;
        head.tokens = int(head.order.size());
        if (head.clusters < head.top || head.tokens % head.clusters ||
            head.tokens != llama_vocab_n_tokens(llama_model_get_vocab(model.get())) ||
            *std::min_element(head.order.begin(), head.order.end()) < 0 ||
            *std::max_element(head.order.begin(), head.order.end()) >= head.tokens)
            throw std::runtime_error("Grupos del borrador inválidos");
        edge_draft_head(&head);
    }
    DraftHead head;
#endif
    void copy(const float *h) {
        if (!h) throw std::runtime_error("Falta el estado oculto para el borrador");
        std::copy(h, h + width, state.begin());
    }
    llama_context *target;
    std::unique_ptr<llama_model, Free<llama_model_free>> model;
    std::unique_ptr<llama_context, Free<llama_free>> context;
    std::unique_ptr<llama_batch_ext, Free<llama_batch_ext_free>> batch;
    std::vector<float> state;
    int width = 0;
};
} // namespace edge
