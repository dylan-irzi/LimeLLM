// Lectura de texto completa con un modelo aleatorio pequeño, con y sin imágenes. Comprueba que el
// resultado no depende de cuántas teselas avanzan a la vez ni de si calcula la CPU o la NPU:
// detecta carreras entre teselas. Uso: programa archivo-temporal.gguf
#include "qwen35/model.hpp"
#include "random_model.hpp"
#include <cstdio>
using namespace edge::qwen35;

static constexpr int D = 256;
static void write(const char *path) {
    const int F = 512, heads = 4, kv = 2, d = 64, S = 128, vh = 32, kh = 16, layers = 6, every = 3, vocab = 50, classes = 3;
    const int inner = vh * S, channels = 2 * kh * S + inner;
    Maker m("qwen35.");
    m.number("embedding_length", D); m.number("feed_forward_length", F); m.number("attention.head_count", heads); m.number("attention.head_count_kv", kv);
    m.number("attention.key_length", d); m.number("attention.value_length", d); m.number("rope.dimension_count", d / 2);
    m.number("ssm.time_step_rank", vh); m.number("ssm.group_count", kh); m.number("ssm.state_size", S); m.number("ssm.conv_kernel", 4); m.number("ssm.inner_size", inner);
    m.number("full_attention_interval", every); m.number("block_count", layers);
    m.real("attention.layer_norm_rms_epsilon", 1e-6f);
    m.real("rope.freq_base", 1e7f);
    const int32_t sections[] = {6, 5, 5, 0};
    gguf_set_arr_data(m.g.get(), "qwen35.rope.dimension_sections", GGUF_TYPE_INT32, sections, 4);
    const char *labels[] = {"A", "B", "C"};
    gguf_set_arr_str(m.g.get(), "qwen35.classifier.output_labels", labels, classes);
    const auto weight = [&](const std::string &name, int K, int N) { m.tensor(name, GGML_TYPE_Q4_0, {K, N}, 0, 1 / std::sqrt(float(K))); };
    const auto vector = [&](const std::string &name, int n, float mean, float spread) { m.tensor(name, GGML_TYPE_F32, {n}, mean, spread); };
    weight("token_embd.weight", D, vocab);
    for (int i = 0; i < layers; ++i) {
        const auto b = "blk." + std::to_string(i) + ".";
        vector(b + "attn_norm.weight", D, 1, .1f);
        vector(b + "post_attention_norm.weight", D, 1, .1f);
        if ((i + 1) % every) {
            weight(b + "attn_qkv_gate.weight", D, channels + inner);
            weight(b + "ssm_out.weight", inner, D);
            m.tensor(b + "ssm_conv1d.weight", GGML_TYPE_F32, {4, channels}, .3f, .2f);
            vector(b + "ssm_dt.bias", vh, -3, 1);
            vector(b + "ssm_a", vh, -1, .2f);
            vector(b + "ssm_norm.weight", S, 1, .1f);
            m.tensor(b + "ssm_beta_alpha.weight", GGML_TYPE_BF16, {D, 2 * vh}, 0, .05f);
        } else {
            weight(b + "attn_q.weight", D, 2 * heads * d);
            weight(b + "attn_k.weight", D, kv * d);
            weight(b + "attn_v.weight", D, kv * d);
            weight(b + "attn_output.weight", heads * d, D);
            vector(b + "attn_q_norm.weight", d, 1, .1f);
            vector(b + "attn_k_norm.weight", d, 1, .1f);
        }
        weight(b + "ffn_gate.weight", D, F);
        weight(b + "ffn_up.weight", D, F);
        weight(b + "ffn_down.weight", F, D);
    }
    vector("output_norm.weight", D, 1, .1f);
    m.tensor("cls.output.weight", GGML_TYPE_BF16, {D, classes}, 0, .1f);
    for (const auto &[name, slots] : {std::pair<std::string, int>{"decision.bbox", 1}, {"decision.bbox_quality", 4}}) {
        const int width = 16;
        vector(name + ".norm.weight", D, 1, .1f); vector(name + ".norm.bias", D, 0, .1f);
        m.tensor(name + ".in.weight", GGML_TYPE_BF16, {slots * D, width}, 0, .05f); vector(name + ".in.bias", width, 0, .1f);
        m.tensor(name + ".out.weight", GGML_TYPE_BF16, {width, 1}, 0, .2f); vector(name + ".out.bias", 1, 0, .1f);
    }
    m.save(path);
}

int main(int argc, char **argv) {
    if (argc != 2) { std::puts("Falta la ruta de un archivo temporal"); return 2; }
    write(argv[1]);
    std::vector<float> rows(size_t(2) * 40 * D);    // dos imágenes de hasta 40 tokens
    std::mt19937 rng(5);
    for (auto &x : rows) x = std::normal_distribution<float>()(rng);
    // Texto de T tokens. Con 400 hay más teselas que ranuras: unas entran en una capa de atención
    // cuando otras aún no han salido de la anterior.
    struct Case { int T; std::vector<Picture> pictures; bool box; };
    const std::vector<Case> cases{{1, {}, false}, {5, {}, false}, {65, {}, false}, {400, {}, false}, {81, {}, true}, {50, {{3, 5, 8, rows.data()}}, false},
                                  {50, {{3, 8, 5, rows.data()}}, false}, {90, {{0, 5, 8, rows.data()}, {50, 6, 4, &rows[40 * D]}}, true}, {7, {}, true}};
    std::vector<std::vector<float>> first;
    int failures = 0;
    for (auto &w : ways()) {
        setenv("EDGE_SLOTS", w.slots, 1);
        Model m(argv[1], w.threads, w.budget, 1000, 0);
        size_t i = 0;
        for (auto &c : cases) {
            std::vector<int32_t> ids(c.T);
            for (int t = 0; t < c.T; ++t) ids[t] = (t * 7 + t / 11) % 50;
            const float *y = m.read(ids, c.pictures, c.box);
            std::vector<float> got(y, y + (c.box ? 5 : 3));
            for (float x : got) failures += !std::isfinite(x) || (c.box && !(x > 0 && x < 1));
            if (i == first.size()) first.push_back(got);
            if (got != first[i++]) { std::printf("FALLO: caso %d, %d tokens con %s ranuras y %d hilos: %g en vez de %g\n", int(i), c.T, w.slots, w.threads, got[0], first[i - 1][0]); ++failures; }
        }
        failures += misuse(w, m.stats(), true);
        const auto refuses = [&](const char *what, const std::vector<int32_t> &ids, const std::vector<Picture> &p, bool box) {
            try { m.read(ids, p, box); std::printf("FALLO: admite %s\n", what); ++failures; } catch (const std::runtime_error &) {}
        };
        refuses("un token inexistente", {50}, {}, false);
        refuses("una imagen que no cabe", {1, 2, 3}, {{1, 2, 2, rows.data()}}, false);
        refuses("una caja sin sus marcas", {1, 2, 3}, {}, true);
    }
    // Cambiar el texto, poner una imagen o girarla cambia la respuesta.
    for (size_t i = 0; i < first.size(); ++i) for (size_t j = 0; j < i; ++j) if (first[i] == first[j]) { std::printf("FALLO: los casos %d y %d dan lo mismo\n", int(j + 1), int(i + 1)); ++failures; }
    std::remove(argv[1]);
    std::puts(failures ? "modelo: hay fallos" : "modelo: bien");
    return failures ? 1 : 0;
}
