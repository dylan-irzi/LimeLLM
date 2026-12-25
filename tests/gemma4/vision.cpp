// Codificador de imágenes de Gemma 4 con pesos aleatorios. Se compara con una versión directa en F32
// y, como tests/qwen35/vision.cpp, el resultado debe ser el mismo con cualquier número de teselas a la
// vez, en CPU y en NPU. Uso: programa archivo-temporal.gguf
#include "gemma4/vision.hpp"
#include "../qwen35/random_model.hpp"
#include <cstdio>
using namespace edge::gemma4;

static constexpr int D = 256, F = 512, heads = 4, d = D / heads, layers = 3, E = 96, reach = 40;
static void write(const char *path, const char *kind, float odd = 2) {
    Maker m("clip.vision.");
    gguf_set_val_str(m.g.get(), "clip.vision.projector_type", kind);
    m.number("embedding_length", D); m.number("feed_forward_length", F); m.number("attention.head_count", heads); m.number("block_count", layers);
    m.number("patch_size", 16); m.number("projection_dim", E);
    m.real("attention.layer_norm_epsilon", 1e-6f);
    m.tensor("v.patch_embd.weight", GGML_TYPE_F32, {16, 16, 3, D}, 0, .05f);
    m.tensor("v.position_embd.weight", GGML_TYPE_F32, {D, reach, 2}, 0, .5f);
    m.tensor("mm.input_projection.weight", GGML_TYPE_BF16, {D, E}, 0, 1 / std::sqrt(float(D)));
    for (int i = 0; i < layers; ++i) {
        const auto b = "v.blk." + std::to_string(i) + ".";
        const auto linear = [&](const std::string &name, int K, int N, float in) {
            m.tensor(b + name + ".weight", GGML_TYPE_BF16, {K, N}, 0, 1 / std::sqrt(float(K)));
            m.tensor(b + name + ".input_min", GGML_TYPE_F32, {1}, -in, 0); m.tensor(b + name + ".input_max", GGML_TYPE_F32, {1}, in, 0);
            m.tensor(b + name + ".output_min", GGML_TYPE_F32, {1}, -2.2f, 0); m.tensor(b + name + ".output_max", GGML_TYPE_F32, {1}, 2.1f, 0);
        };
        linear("attn_q", D, D, 2); linear("attn_k", D, D, i ? 2 : odd); linear("attn_v", D, D, 2); linear("attn_out", D, D, 1.5f);
        linear("ffn_gate", D, F, 2.5f); linear("ffn_up", D, F, 2.5f); linear("ffn_down", F, D, 1);
        for (const char *name : {"ln1", "ln2", "attn_post_norm", "ffn_post_norm"}) m.tensor(b + name + ".weight", GGML_TYPE_F32, {D}, 1, .1f);
        for (const char *name : {"attn_q_norm", "attn_k_norm"}) m.tensor(b + name + ".weight", GGML_TYPE_F32, {d}, .5f, .05f);
    }
    m.save(path);
}

using Rows = std::vector<std::vector<float>>;
static void norm(std::vector<float> &x, const std::vector<float> *w) {
    double s = 0;
    for (float v : x) s += v * v;
    s = 1 / std::sqrt(s / x.size() + 1e-6);
    for (size_t i = 0; i < x.size(); ++i) x[i] *= s * (w ? (*w)[i] : 1);
}
// El mismo cálculo escrito de la forma más simple, con los parches por filas.
static std::vector<float> plain(const char *path, const std::vector<uint8_t> &rgb, int width, int height) {
    const File f(path, "clip.vision.");
    const int across = width / 16, down = height / 16, P = across * down;
    const auto times = [&](const std::vector<float> &x, const std::vector<float> &w) {
        std::vector<float> y(w.size() / x.size());
        for (size_t n = 0; n < y.size(); ++n) for (size_t k = 0; k < x.size(); ++k) y[n] += x[k] * w[n * x.size() + k];
        return y;
    };
    const auto linear = [&](Rows x, const std::string &name, int K, int N) {
        const auto w = f.floats(name + ".weight", {K, N});
        const auto clip = [&](std::vector<float> &v, const char *side) {
            const float least = f.vector(name + side + "_min", {1})[0], most = f.vector(name + side + "_max", {1})[0];
            for (float &a : v) a = std::clamp(a, least, most);
        };
        for (auto &r : x) { clip(r, ".input"); r = times(r, w); clip(r, ".output"); }
        return x;
    };
    const auto patch = f.floats("v.patch_embd.weight", {16, 16, 3, D}), places = f.floats("v.position_embd.weight", {D, reach, 2});
    Rows h;
    for (int p = 0; p < P; ++p) {
        std::vector<float> x;
        for (int c = 0; c < 3; ++c) for (int y = 0; y < 16; ++y) for (int j = 0; j < 16; ++j) x.push_back(rgb[size_t((p / across * 16 + y) * width + p % across * 16 + j) * 3 + c] / 255.f * 2 - 1);
        h.push_back(times(x, patch));
        for (int i = 0; i < D; ++i) h[p][i] += places[size_t(p % across) * D + i] + places[size_t(reach + p / across) * D + i];
    }
    for (int l = 0; l < layers; ++l) {
        const auto b = "v.blk." + std::to_string(l) + ".";
        const auto normed = [&](Rows x, const char *name) { const auto w = f.vector(b + name + ".weight", {D}); for (auto &r : x) norm(r, &w); return x; };
        const auto sum = [&](const Rows &x) { for (int p = 0; p < P; ++p) for (int i = 0; i < D; ++i) h[p][i] += x[p][i]; };
        const auto in = normed(h, "ln1");
        const auto nq = f.vector(b + "attn_q_norm.weight", {d}), nk = f.vector(b + "attn_k_norm.weight", {d});
        // Una cabeza de una fila, con su norma y su giro.
        const auto cut = [&](const Rows &x, int p, int j, const std::vector<float> *w) {
            std::vector<float> v(x[p].begin() + j * d, x[p].begin() + (j + 1) * d);
            norm(v, w);
            if (w) for (int a = 0; a < 2; ++a) for (int i = 0; i < d / 4; ++i) {
                const double angle = (a ? p / across : p % across) * std::pow(100., -double(i) / (d / 4));
                float &s = v[a * d / 2 + i], &t = v[a * d / 2 + d / 4 + i];
                const float s0 = s, t0 = t;
                s = float(s0 * std::cos(angle) - t0 * std::sin(angle)); t = float(s0 * std::sin(angle) + t0 * std::cos(angle));
            }
            return v;
        };
        const auto q = linear(in, b + "attn_q", D, D), k = linear(in, b + "attn_k", D, D), v = linear(in, b + "attn_v", D, D);
        Rows out(P, std::vector<float>(D));
        for (int j = 0; j < heads; ++j) {
            Rows K, V;
            for (int p = 0; p < P; ++p) { K.push_back(cut(k, p, j, &nk)); V.push_back(cut(v, p, j, nullptr)); }
            for (int p = 0; p < P; ++p) {
                const auto x = cut(q, p, j, &nq);
                std::vector<double> w(P);
                double total = 0;
                for (int n = 0; n < P; ++n) { double s = 0; for (int i = 0; i < d; ++i) s += x[i] * K[n][i]; total += w[n] = std::exp(s); }
                for (int n = 0; n < P; ++n) for (int i = 0; i < d; ++i) out[p][j * d + i] += float(w[n] / total * V[n][i]);
            }
        }
        sum(normed(linear(out, b + "attn_out", D, D), "attn_post_norm"));
        const auto wide = normed(h, "ln2");
        auto gate = linear(wide, b + "ffn_gate", D, F);
        const auto up = linear(wide, b + "ffn_up", D, F);
        for (int p = 0; p < P; ++p) for (int i = 0; i < F; ++i) { const double g = gate[p][i]; gate[p][i] = float(.5 * g * (1 + std::tanh(std::sqrt(2 / M_PI) * (g + .044715 * g * g * g)))) * up[p][i]; }
        sum(normed(linear(gate, b + "ffn_down", F, D), "ffn_post_norm"));
    }
    std::vector<float> result;
    const auto project = f.floats("mm.input_projection.weight", {D, E});
    for (int y = 0; y < down; y += 3) for (int x = 0; x < across; x += 3) {
        std::vector<float> mean(D);
        for (int j = 0; j < 9; ++j) for (int i = 0; i < D; ++i) mean[i] += h[size_t(y + j / 3) * across + x + j % 3][i] / 9 * 16;
        norm(mean, nullptr);
        const auto t = times(mean, project);
        result.insert(result.end(), t.begin(), t.end());
    }
    return result;
}

int main(int argc, char **argv) {
    if (argc != 2) { std::puts("Falta la ruta de un archivo temporal"); return 2; }
    int failures = 0;
    const auto rejects = [&](int width, const char *what) {
        try { Vision v(argv[1], 1, 0, 100, width, 0); std::printf("FALLO: admite %s\n", what); ++failures; } catch (const std::runtime_error &) {}
    };
    write(argv[1], "gemma3"); rejects(E, "el archivo de otro modelo");
    write(argv[1], "gemma4v", 3); rejects(E, "rangos de entrada distintos en q, k y v");
    write(argv[1], "gemma4v"); rejects(2 * E, "otra anchura");
    const std::vector<std::pair<int, int>> sizes{{48, 48}, {144, 48}, {48, 96}, {336, 240}, {480, 432}};       // de 1 a 90 tokens
    std::vector<std::vector<float>> first;
    for (auto &w : ways()) {
        setenv("EDGE_SLOTS", w.slots, 1);
        Vision v(argv[1], w.threads, w.budget, 100, E, 0);
        for (size_t i = 0; i < sizes.size(); ++i) {
            const auto [width, height] = sizes[i];
            std::vector<uint8_t> rgb(size_t(width) * height * 3);
            for (size_t p = 0; p < rgb.size(); ++p) rgb[p] = uint8_t(p * 7 + p / 97 * 31);
            const size_t tokens = size_t(width / 48) * (height / 48);
            std::vector<float> got(tokens * E);
            v.read(rgb.data(), width, height, got.data());
            if (i < first.size()) {
                if (got != first[i]) { std::printf("FALLO: %dx%d con %s ranuras y %d hilos: %g en vez de %g\n", width, height, w.slots, w.threads, got[0], first[i][0]); ++failures; }
                continue;
            }
            first.push_back(got);
            const auto exact = plain(argv[1], rgb, width, height);
            double worst = 1;
            for (size_t t = 0; t < tokens; ++t) {
                const float *a = &got[t * E], *b = &exact[t * E];
                worst = std::min(worst, double(dot(a, b, E)) / std::sqrt(double(dot(a, a, E)) * dot(b, b, E)));
            }
            if (!(worst > .995)) { std::printf("FALLO: %dx%d se parece %.4f a la versión directa\n", width, height, worst); ++failures; }
        }
        failures += misuse(w, v.stats(), false);
        std::vector<uint8_t> rgb(96 * 96 * 3);
        std::vector<float> to(4 * E);
        for (const auto &[width, height] : {std::pair<int, int>{64, 96}, {48, 32}, {0, 48}, {48, 16 * (reach + 2)}})
            try { v.read(rgb.data(), width, height, to.data()); std::printf("FALLO: admite %dx%d\n", width, height); ++failures; } catch (const std::runtime_error &) {}
    }
    std::remove(argv[1]);
    std::puts(failures ? "imágenes de Gemma 4: hay fallos" : "imágenes de Gemma 4: bien");
    return failures ? 1 : 0;
}
