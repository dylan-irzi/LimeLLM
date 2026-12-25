// Referencia de Gemma 4 con imágenes: el mismo texto y las mismas imágenes con llama.cpp en CPU, que
// las lee con su biblioteca mtmd. Las recibe ya en su tamaño, para comparar solo el modelo.
// Necesita una llama.cpp con -DLLAMA_BUILD_MTMD=ON. El motor no la necesita, así que board-build.sh
// no compila este archivo.
// Uso: gemma-ref modelo.gguf mmproj.gguf tokens-por-imagen tokens-de-respuesta < casos
//   Un caso por línea: imagen [TAB imagen...] TAB pregunta. Escribe una respuesta por línea, en JSON.
// Con REF_IMAGES=archivo guarda ahí los valores de cada imagen, para benchmarks/npu/vision_check.cpp.
#include "image.hpp"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "nlohmann/json.hpp"
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
using namespace edge;

int main(int argc, char **argv) try {
    if (argc != 5) { std::cerr << "Uso: gemma-ref modelo.gguf mmproj.gguf tokens-por-imagen tokens-de-respuesta < casos\n"; return 2; }
    const auto log = [](ggml_log_level l, const char *t, void *) { if (l == GGML_LOG_LEVEL_WARN || l == GGML_LOG_LEVEL_ERROR) std::fputs(t, stderr); };
    llama_log_set(log, nullptr);
    mtmd_log_set(log, nullptr);
    llama_backend_init();
    const int threads = std::getenv("REF_THREADS") ? std::atoi(std::getenv("REF_THREADS")) : 4, most = std::atoi(argv[3]);
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> m(llama_model_load_from_file(argv[1], mp), llama_model_free);
    if (!m) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = 8192;
    cp.n_threads = cp.n_threads_batch = threads;
    std::unique_ptr<llama_context, decltype(&llama_free)> c(llama_init_from_model(m.get(), cp), llama_free);
    auto p = mtmd_context_params_default();
    p.use_gpu = false;
    p.n_threads = threads;
    p.warmup = false;
    p.image_min_tokens = 1;                 // no cambia el tamaño que ya traen
    p.image_max_tokens = most;
    std::unique_ptr<mtmd_context, decltype(&mtmd_free)> eyes(mtmd_init_from_file(argv[2], m.get(), p), mtmd_free);
    if (!c || !eyes) return 1;
    const auto *v = llama_model_get_vocab(m.get());
    std::ofstream dump;
    if (const char *path = std::getenv("REF_IMAGES")) dump.open(path, std::ios::binary);
    for (std::string line; std::getline(std::cin, line);) {
        std::vector<std::string> parts;
        std::istringstream cells(line);
        for (std::string s; std::getline(cells, s, '\t');) parts.push_back(s);
        std::string text = "<bos><|turn>user\n";
        std::vector<std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)>> bitmaps;
        std::vector<const mtmd_bitmap *> list;
        for (size_t i = 0; i + 1 < parts.size(); ++i) {
            auto rgb = image::decode(image::load(parts[i]));
            const auto size = image::fill(rgb.width, rgb.height, 48, most);
            rgb = image::resize(std::move(rgb), size.first, size.second);
            bitmaps.emplace_back(mtmd_bitmap_init(rgb.width, rgb.height, rgb.data.data()), mtmd_bitmap_free);
            list.push_back(bitmaps.back().get());
            text += std::string("\n\n") + mtmd_get_marker(eyes.get()) + "\n\n";
        }
        text += parts.back() + "<turn|>\n<|turn>model\n";
        std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> chunks(mtmd_input_chunks_init(), mtmd_input_chunks_free);
        mtmd_input_text in{};
        in.text = text.c_str();
        in.text_len = text.size();
        in.parse_special = true;
        if (mtmd_tokenize(eyes.get(), chunks.get(), &in, list.data(), list.size())) throw std::runtime_error("mtmd_tokenize");
        llama_memory_clear(llama_get_memory(c.get()), true);
        llama_pos pos = 0;
        for (size_t k = 0; k < mtmd_input_chunks_size(chunks.get()); ++k) {
            const auto *x = mtmd_input_chunks_get(chunks.get(), k);
            const bool last = k + 1 == mtmd_input_chunks_size(chunks.get());
            if (mtmd_input_chunk_get_type(x) != MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                if (mtmd_helper_eval_chunk_single(eyes.get(), c.get(), x, pos, 0, 512, last, &pos)) throw std::runtime_error("texto");
                continue;
            }
            if (mtmd_encode_chunk(eyes.get(), x)) throw std::runtime_error("mtmd_encode_chunk");
            float *y = mtmd_get_output_embd(eyes.get());
            const int32_t h[] = {int32_t(mtmd_input_chunk_get_n_tokens(x)), llama_model_n_embd(m.get())};
            if (dump.is_open()) dump.write(reinterpret_cast<const char *>(h), 8).write(reinterpret_cast<const char *>(y), size_t(h[0]) * h[1] * 4).flush();
            if (mtmd_helper_decode_image_chunk(eyes.get(), c.get(), x, y, pos, 0, 512, &pos, nullptr, nullptr)) throw std::runtime_error("imagen");
        }
        std::string answer;
        const int prompt = pos;
        for (int i = 0; i < std::atoi(argv[4]); ++i) {
            const float *y = llama_get_logits_ith(c.get(), -1);
            llama_token id = llama_token(std::max_element(y, y + llama_vocab_n_tokens(v)) - y);
            if (llama_vocab_is_eog(v, id)) break;
            char piece[256];
            answer.append(piece, std::max(0, llama_token_to_piece(v, id, piece, sizeof piece, 0, false)));
            if (llama_decode(c.get(), llama_batch_get_one(&id, 1))) throw std::runtime_error("decode");
        }
        std::cout << nlohmann::json{{"prompt_tokens", prompt}, {"answer", answer}}.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) << std::endl;
    }
} catch (const std::exception &e) { std::cerr << "gemma-ref: " << e.what() << '\n'; return 1; }
