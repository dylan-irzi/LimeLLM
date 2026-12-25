// GGUF pequeños con pesos aleatorios, para probar el motor sin descargar ningún modelo.
#pragma once
#include "qwen35/runner.hpp"
#include <random>

namespace edge::qwen35 {
struct Maker {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{ggml_init({size_t(96) << 20, nullptr, false}), ggml_free};
    std::unique_ptr<gguf_context, decltype(&gguf_free)> g{gguf_init_empty(), gguf_free};
    std::string prefix;                             // de las claves de metadatos
    std::mt19937 rng{3};
    std::normal_distribution<float> gauss;

    explicit Maker(const char *prefix) : prefix(prefix) {}
    void number(const char *key, uint32_t v) { gguf_set_val_u32(g.get(), (prefix + key).c_str(), v); }
    void real(const char *key, float v) { gguf_set_val_f32(g.get(), (prefix + key).c_str(), v); }
    // mean: valor medio, para que las normas y las convoluciones no anulen la señal.
    void tensor(const std::string &name, ggml_type type, std::vector<int64_t> size, float mean, float spread) {
        auto *t = ggml_new_tensor(ctx.get(), type, int(size.size()), size.data());
        ggml_set_name(t, name.c_str());
        std::vector<float> f(ggml_nelements(t));
        for (auto &x : f) x = mean + spread * gauss(rng);
        if (type == GGML_TYPE_F32) std::memcpy(t->data, f.data(), f.size() * 4);
        else if (type == GGML_TYPE_BF16) ggml_fp32_to_bf16_row(f.data(), static_cast<ggml_bf16_t *>(t->data), f.size());
        else if (type == GGML_TYPE_F16) ggml_fp32_to_fp16_row(f.data(), static_cast<ggml_fp16_t *>(t->data), f.size());
        else ggml_quantize_chunk(type, f.data(), t->data, 0, f.size() / size[0], size[0], nullptr);
        gguf_add_tensor(g.get(), t);
    }
    void save(const char *path) { require(gguf_write_to_file(g.get(), path, false), "escritura del modelo de prueba"); }
};

// Cada forma de calcular debe dar exactamente lo mismo: teselas a la vez, memoria de la NPU e hilos.
struct Way { const char *slots; uint64_t budget; int threads; };
inline std::vector<Way> ways() {
    std::vector<Way> w{{"1", 0, 4}, {"3", 0, 4}, {"2", 0, 3}};
#ifdef EDGE_NPU2
    w.push_back({"4", 1ull << 30, 4});
    w.push_back({"3", 20ull << 20, 4});            // parte de las matrices en cada sitio
#endif
    return w;
}
// Fallos en cómo se repartió el trabajo.
inline int misuse(const Way &w, const Stats &s, bool split) {
    int failures = 0;
    if (s.failed || (w.budget && !s.npu_jobs)) { std::puts("FALLO: la NPU no ha calculado bien"); ++failures; }
    if (split && w.budget && (w.budget < 1ull << 30) != (s.cpu_jobs > 0)) { std::printf("FALLO: reparto inesperado, %d productos en CPU\n", int(s.cpu_jobs)); ++failures; }
    return failures;
}
} // namespace edge::qwen35
