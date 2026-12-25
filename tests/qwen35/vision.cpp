// Codificador de imágenes completo con pesos aleatorios. Como model.cpp: el resultado debe ser el
// mismo con cualquier número de teselas a la vez, en CPU y en NPU. Uso: programa archivo-temporal.gguf
#include "qwen35/vision.hpp"
#include "random_model.hpp"
#include <cstdio>
using namespace edge::qwen35;

static constexpr int E = 512;
static void write(const char *path, const char *kind) {
    const int D = 256, F = 512, heads = 4, layers = 3, grid = 6;
    Maker m("clip.vision.");
    gguf_set_val_str(m.g.get(), "clip.projector_type", kind);
    m.number("embedding_length", D); m.number("feed_forward_length", F); m.number("attention.head_count", heads); m.number("block_count", layers);
    m.number("patch_size", 16); m.number("spatial_merge_size", 2); m.number("projection_dim", E);
    m.number("image_min_pixels", 65536); m.number("image_max_pixels", 1 << 20);
    m.real("attention.layer_norm_epsilon", 1e-6f);
    const float half[] = {.5f, .5f, .5f};
    for (const char *key : {"clip.vision.image_mean", "clip.vision.image_std"}) gguf_set_arr_data(m.g.get(), key, GGUF_TYPE_FLOAT32, half, 3);
    const auto vector = [&](const std::string &name, int n, float mean, float spread) { m.tensor(name, GGML_TYPE_F32, {n}, mean, spread); };
    const auto linear = [&](const std::string &name, int K, int N) { m.tensor(name + ".weight", GGML_TYPE_F16, {K, N}, 0, 1 / std::sqrt(float(K))); vector(name + ".bias", N, 0, .1f); };
    const auto norm = [&](const std::string &name) { vector(name + ".weight", D, 1, .1f); vector(name + ".bias", D, 0, .1f); };
    m.tensor("v.patch_embd.weight", GGML_TYPE_F16, {16, 16, 3, D}, 0, .03f);
    m.tensor("v.patch_embd.weight.1", GGML_TYPE_F16, {16, 16, 3, D}, 0, .03f);
    vector("v.patch_embd.bias", D, 0, .1f);
    m.tensor("v.position_embd.weight", GGML_TYPE_F32, {D, grid * grid}, 0, .5f);
    for (int i = 0; i < layers; ++i) {
        const auto b = "v.blk." + std::to_string(i) + ".";
        linear(b + "attn_qkv", D, 3 * D); linear(b + "attn_out", D, D); linear(b + "ffn_up", D, F); linear(b + "ffn_down", F, D);
        norm(b + "ln1"); norm(b + "ln2");
    }
    norm("v.post_ln");
    linear("mm.0", 4 * D, 4 * D);
    linear("mm.2", 4 * D, E);
    m.save(path);
}

int main(int argc, char **argv) {
    if (argc != 2) { std::puts("Falta la ruta de un archivo temporal"); return 2; }
    int failures = 0;
    write(argv[1], "otro");
    try { Vision v(argv[1], 1, 0, 100, E, 0); std::puts("FALLO: admite el archivo de otro modelo"); ++failures; } catch (const std::runtime_error &) {}
    write(argv[1], "qwen3vl_merger");
    try { Vision v(argv[1], 1, 0, 100, 2 * E, 0); std::puts("FALLO: admite otra anchura"); ++failures; } catch (const std::runtime_error &) {}
    const std::vector<std::pair<int, int>> sizes{{64, 32}, {32, 64}, {160, 96}, {672, 416}, {96, 96}};     // de 2 a 273 tokens
    std::vector<std::vector<float>> first;
    for (auto &w : ways()) {
        setenv("EDGE_SLOTS", w.slots, 1);
        Vision v(argv[1], w.threads, w.budget, 300, E, 0);
        for (size_t i = 0; i < sizes.size(); ++i) {
            const auto [width, height] = sizes[i];
            std::vector<uint8_t> rgb(size_t(width) * height * 3);
            for (size_t p = 0; p < rgb.size(); ++p) rgb[p] = uint8_t(p * 7 + p / 97 * 31);
            std::vector<float> got(size_t(width / 32) * (height / 32) * E);
            v.read(rgb.data(), width, height, got.data());
            for (float x : got) if (!std::isfinite(x)) { std::puts("FALLO: valor no finito"); ++failures; break; }
            if (i == first.size()) first.push_back(got);
            if (got != first[i]) { std::printf("FALLO: %dx%d con %s ranuras y %d hilos: %g en vez de %g\n", width, height, w.slots, w.threads, got[0], first[i][0]); ++failures; }
        }
        failures += misuse(w, v.stats(), false);
        std::vector<uint8_t> rgb(64 * 64 * 3);
        std::vector<float> to(4 * E);
        for (const auto &[width, height] : {std::pair<int, int>{48, 64}, {32, 32}, {0, 64}})
            try { v.read(rgb.data(), width, height, to.data()); std::printf("FALLO: admite %dx%d\n", width, height); ++failures; } catch (const std::runtime_error &) {}
    }
    std::remove(argv[1]);
    std::puts(failures ? "imágenes: hay fallos" : "imágenes: bien");
    return failures ? 1 : 0;
}
