// Referencia de SenseNova-Decision: las mismas peticiones con llama.cpp en CPU, que lee el texto
// con su grafo y las imágenes con su biblioteca mtmd. Las cabezas de localización no están en ese
// grafo: aquí se calculan a partir de sus estados.
// Necesita una llama.cpp con tools/npu/llama-decision-ref.patch, que salta los tensores
// decision.* del GGUF, y -DLLAMA_BUILD_MTMD=ON. El motor no la necesita, así que board-build.sh
// no compila este archivo.
// Uso: decision-ref modelo.gguf contexto [mmproj.gguf [tokens-por-imagen]] < peticiones.jsonl > respuestas.jsonl
// Comparar con: limellm-npu-exp --model modelo.gguf [--mmproj mmproj.gguf] --decide - < peticiones.jsonl
// Con REF_IMAGES=archivo guarda ahí los valores de cada imagen, para benchmarks/npu/vision_check.cpp.
#include "decision.hpp"
#include "gguf.h"
#include "image.hpp"
#include "llama.h"
#include "mtmd.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
using namespace edge;
using decision::json;

struct Heads {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> data{nullptr, ggml_free};
    explicit Heads(const char *path) {
        ggml_context *c = nullptr;
        gguf_context *g = gguf_init_from_file(path, {true, &c});
        if (!g) throw std::runtime_error("GGUF");
        std::ifstream f(path, std::ios::binary);
        data.reset(ggml_init({size_t(64) << 20, nullptr, false}));
        for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
            const char *name = gguf_get_tensor_name(g, i);
            if (std::strncmp(name, "decision.", 9)) continue;
            auto *t = ggml_dup_tensor(data.get(), ggml_get_tensor(c, name));
            ggml_set_name(t, name);
            f.seekg(gguf_get_data_offset(g) + gguf_get_tensor_offset(g, i));
            f.read(static_cast<char *>(t->data), ggml_nbytes(t));
        }
        gguf_free(g);
        ggml_free(c);
    }
    std::vector<float> get(const std::string &name) const {
        const auto *t = ggml_get_tensor(data.get(), name.c_str());
        if (!t) throw std::runtime_error("falta " + name);
        std::vector<float> v(ggml_nelements(t));
        if (t->type == GGML_TYPE_F32) std::memcpy(v.data(), t->data, v.size() * 4);
        else ggml_get_type_traits(t->type)->to_float(t->data, v.data(), v.size());
        return v;
    }
    // states: slots filas de D valores.
    float run(const std::string &name, const float *states, int slots, int D) const {
        const auto w = get(name + ".norm.weight"), b = get(name + ".norm.bias"), in = get(name + ".in.weight"), in_b = get(name + ".in.bias"), out = get(name + ".out.weight"), out_b = get(name + ".out.bias");
        std::vector<double> x;
        for (int s = 0; s < slots; ++s, states += D) {
            double mean = 0, var = 0;
            for (int i = 0; i < D; ++i) mean += states[i] / double(D);
            for (int i = 0; i < D; ++i) var += (states[i] - mean) * (states[i] - mean) / D;
            for (int i = 0; i < D; ++i) x.push_back((states[i] - mean) / std::sqrt(var + 1e-5) * w[i] + b[i]);
        }
        double y = out_b[0];
        for (size_t i = 0; i < in_b.size(); ++i) {
            double v = in_b[i];
            for (size_t k = 0; k < x.size(); ++k) v += in[i * x.size() + k] * x[k];
            y += v / (1 + std::exp(-v)) * out[i];
        }
        return float(1 / (1 + std::exp(-y)));
    }
};

struct States { int D = 0; std::vector<float> data; };      // salida normalizada de todos los tokens

int main(int argc, char **argv) try {
    if (argc < 3 || argc > 5) { std::cerr << "Uso: decision-ref modelo.gguf contexto [mmproj.gguf [tokens-por-imagen]] < peticiones.jsonl\n"; return 2; }
    const auto log = [](ggml_log_level l, const char *t, void *) { if (l == GGML_LOG_LEVEL_WARN || l == GGML_LOG_LEVEL_ERROR) std::fputs(t, stderr); };
    llama_log_set(log, nullptr);
    mtmd_log_set(log, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> m(llama_model_load_from_file(argv[1], mp), llama_model_free);
    if (!m) return 1;
    const int threads = std::getenv("REF_THREADS") ? std::atoi(std::getenv("REF_THREADS")) : 4;
    States states;
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = std::atoi(argv[2]);
    cp.n_threads = cp.n_threads_batch = threads;
    cp.embeddings = true;
    cp.cb_eval_user_data = &states;
    cp.cb_eval = [](ggml_tensor *t, bool ask, void *to) {
        const bool mine = !std::strcmp(t->name, "result_norm");
        if (ask || !mine) return mine;
        auto &s = *static_cast<States *>(to);
        s.D = t->ne[0];
        s.data.resize(ggml_nelements(t));
        ggml_backend_tensor_get(t, s.data.data(), 0, ggml_nbytes(t));
        return true;
    };
    std::unique_ptr<llama_context, decltype(&llama_free)> c(llama_init_from_model(m.get(), cp), llama_free);
    const char *source = llama_model_chat_template(m.get(), "systemone");
    if (!c || !source) { std::cerr << "No es un GGUF de SenseNova-Decision\n"; return 1; }
    std::unique_ptr<mtmd_context, decltype(&mtmd_free)> eyes(nullptr, mtmd_free);
    if (argc > 3) {
        auto p = mtmd_context_params_default();
        p.use_gpu = false;
        p.n_threads = threads;
        p.warmup = false;
        if (argc > 4) p.image_max_tokens = std::atoi(argv[4]);
        eyes.reset(mtmd_init_from_file(argv[3], m.get(), p));
        if (!eyes) return 1;
    }
    const Heads heads(argv[1]);
    std::vector<std::string> labels;
    for (uint32_t i = 0; i < llama_model_n_cls_out(m.get()); ++i) labels.push_back(llama_model_cls_label(m.get(), i));
    const decision::Template form(source);
    const auto *v = llama_model_get_vocab(m.get());
    llama_token pad = -1;
    llama_tokenize(v, "<|image_pad|>", 13, &pad, 1, false, true);
    const int D = llama_model_n_embd_inp(m.get());
    std::ofstream dump;
    if (const char *path = std::getenv("REF_IMAGES")) dump.open(path, std::ios::binary);
    struct Look { std::vector<float> rows; std::vector<mtmd_decoder_pos> at; llama_pos span; };
    for (std::string line; std::getline(std::cin, line);) {
        const auto request = decision::parse(json::parse(line), labels.size());
        std::vector<Look> looks;
        for (const auto &i : request.images) {
            if (!eyes) throw std::runtime_error("falta mmproj");
            std::string file = i.data;
            if (i.path) { std::ifstream f(i.data, std::ios::binary); file.assign(std::istreambuf_iterator<char>(f), {}); }
            const auto rgb = image::decode(file);
            std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bitmap(mtmd_bitmap_init(rgb.width, rgb.height, rgb.data.data()), mtmd_bitmap_free);
            std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> chunks(mtmd_input_chunks_init(), mtmd_input_chunks_free);
            const mtmd_bitmap *one[] = {bitmap.get()};
            mtmd_input_text text{};
            const std::string marker = mtmd_get_marker(eyes.get());
            text.text = marker.c_str();
            text.text_len = marker.size();
            text.parse_special = true;
            if (mtmd_tokenize(eyes.get(), chunks.get(), &text, one, 1)) throw std::runtime_error("mtmd_tokenize");
            for (size_t k = 0; k < mtmd_input_chunks_size(chunks.get()); ++k) {
                const auto *x = mtmd_input_chunks_get(chunks.get(), k);
                if (mtmd_input_chunk_get_type(x) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
                if (mtmd_encode_chunk(eyes.get(), x)) throw std::runtime_error("mtmd_encode_chunk");
                const size_t n = mtmd_input_chunk_get_n_tokens(x);
                const float *y = mtmd_get_output_embd(eyes.get());
                Look l{{y, y + n * D}, {}, mtmd_input_chunk_get_n_pos(x)};
                for (size_t t = 0; t < n; ++t) l.at.push_back(mtmd_image_tokens_get_decoder_pos(mtmd_input_chunk_get_tokens_image(x), 0, t));
                if (dump) { const int32_t h[] = {int32_t(n), D}; dump.write(reinterpret_cast<const char *>(h), 8); dump.write(reinterpret_cast<const char *>(y), n * D * 4); }
                looks.push_back(std::move(l));
            }
        }
        if (looks.size() != request.images.size()) throw std::runtime_error("mtmd");
        json answers = json::object();
        size_t total = 0;
        for (const auto &q : request.questions) {
            const auto prompt = form.render(request, q, labels);
            std::vector<llama_token> ids(prompt.text.size() + 8);
            const int n = llama_tokenize(v, prompt.text.data(), prompt.text.size(), ids.data(), ids.size(), false, true);
            if (n <= 0) return 1;
            llama_memory_clear(llama_get_memory(c.get()), true);
            std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> b(llama_batch_ext_init(c.get()), llama_batch_ext_free);
            llama_pos pos = 0;
            size_t next = 0;
            int last = 0;
            const auto check = [&](int i) { if (i < 0) throw std::runtime_error("La pregunta no cabe en el contexto"); llama_batch_ext_set_output_embd(b.get(), i, true); last = i; return i; };
            for (int i = 0; i < n; ++i) {
                if (ids[i] != pad || prompt.images.empty()) { const int k = check(llama_batch_ext_add_token(b.get(), 0, ids[i])); llama_batch_ext_set_pos(b.get(), k, &pos); ++pos; continue; }
                auto &l = looks.at(prompt.images.at(next++));
                for (size_t t = 0; t < l.at.size(); ++t) {
                    llama_embd e{};
                    e.data = l.rows.data() + t * D;
                    e.n_rows = 1;
                    e.n_embd = D;
                    const int k = check(llama_batch_ext_add_embd(b.get(), 0, e));
                    const llama_pos where[] = {pos + llama_pos(l.at[t].t), pos + llama_pos(l.at[t].y), pos + llama_pos(l.at[t].x), pos + llama_pos(l.at[t].z)};
                    llama_batch_ext_set_pos(b.get(), k, where);
                }
                pos += l.span;
            }
            if (llama_process(c.get(), LLAMA_PROCESS_TYPE_DECODE, b.get())) return 1;
            if (q.locate()) {
                if (states.data.size() != size_t(last + 1) * states.D) throw std::runtime_error("faltan estados");
                std::vector<float> four;
                for (int i = 6; i >= 0; i -= 2) { const float *s = &states.data[size_t(last - i) * states.D]; four.insert(four.end(), s, s + states.D); }
                float y[5];
                for (int i = 0; i < 4; ++i) y[i] = heads.run("decision.bbox", &four[size_t(i) * states.D], 1, states.D);
                y[4] = heads.run("decision.bbox_quality", four.data(), 4, states.D);
                answers[q.id] = decision::answer(q, y);
            } else answers[q.id] = decision::answer(q, llama_get_embeddings_seq(c.get(), 0));
            total += last + 1;
        }
        std::cout << json{{"answers", answers}, {"usage", {{"input_tokens", total}}}}.dump() << std::endl;
    }
} catch (const std::exception &e) { std::cerr << "decision-ref: " << e.what() << '\n'; return 1; }
