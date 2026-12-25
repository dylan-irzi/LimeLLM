// Codificador de imágenes de Gemma 4: convierte los píxeles en los tokens que lee el modelo de texto.
//
// La imagen se corta en parches de 16 x 16. Cada parche recorre un transformador en el que todos se
// atienden entre sí, y al final cada cuadrado de 3 x 3 parches da un token. El modelo se entrenó con
// la entrada y la salida de cada matriz recortadas a un rango de 256 pasos, así que en INT8 apenas
// pierde precisión. El reparto entre NPU y CPU es el de src/qwen35/runner.hpp.
#pragma once
#include "../qwen35/attention.hpp"
#include "../qwen35/runner.hpp"
#include <cfloat>

namespace edge::gemma4 {
using namespace qwen35;

class Vision : Runner {
    // Add, Gate y Sum leen un producto por columnas. Split y Attend van por cabezas y el resto por filas.
    enum Stage { Patch, Enter, Split, Attend, Leave, Add, Post, Gate, Down, Sum, Merge };
    static constexpr int kSide = 16, kPixels = 3 * kSide * kSide, kAcross = 3, kJoin = kAcross * kAcross;     // lado del parche, sus valores y parches por token

    struct Range {
        float least = -FLT_MAX, most = FLT_MAX;
        void clip(float *x, int n) const { for (int i = 0; i < n; ++i) x[i] = std::min(std::max(x[i], least), most); }
        bool operator!=(const Range &o) const { return least != o.least || most != o.most; }
    };
    // Matrices con la misma entrada, y los rangos de esta y de cada salida.
    struct Linear { Unit *w{}; Range in; std::vector<Range> out; };
    struct Layer { Linear qkv, out, ffn, down; std::vector<float> n1, n2, after1, after2, nq, nk; };

    int D = 0, F = 0, heads = 0, d = 0, E = 0, reach = 0;       // reach: filas y columnas con posición propia
    float eps = 0;
    std::vector<Layer> layers;
    std::vector<float> patch, project;
    uint64_t places = 0;                            // dónde está en el archivo la tabla de posiciones

    // ---- Imagen en curso ----
    int P = 0, across = 0, down = 0;                // parches: total, por fila y por columna
    const uint8_t *pixels{};
    float *result{};
    size_t room = 0;
    Buffer<float> h;
    Buffer<int8_t> Q, K, V;                         // K y V por duplicado, para una capa y la siguiente
    std::vector<Group> groups;                      // los parches de cada tesela
    std::vector<float> q_scale, k_scale, v_scale;   // por cabeza y parche la de Q, por cabeza y grupo las otras
    std::vector<float> place_x, place_y;            // posición de cada columna y de cada fila de parches
    std::vector<float> cs, sn;                      // giro por coordenada: d / 4 ángulos
    int splits = 0, open_tiles = 0;

    // Los parches van por cuadrados de 3 x 3.
    void where(int p, int &x, int &y) const {
        const int square = p / kJoin, wide = across / kAcross;
        x = square % wide * kAcross + p % kAcross;
        y = square / wide * kAcross + p % kJoin / kAcross;
    }
    size_t scale_of(int layer, int head) const { return (layer % 2 * heads + head) * groups.size(); }

    // ---- Orden de las etapas ----
    int pieces(const Tile &t) const override {
        switch (t.stage) {
        case Add: case Sum: return D / kWide;
        case Gate: return F / kWide;
        case Split: case Attend: return heads;
        default: return (t.rows + kStep - 1) / kStep;
        }
    }
    int urgency(const Tile &t) const override {
        switch (t.stage) {
        case Patch: case Attend: return 3;
        case Split: return 2;
        case Add: case Gate: case Sum: return 1;
        case Merge: return 4;
        default: return 0;
        }
    }
    const char *name(int stage) const override {
        static const char *names[] = {"parches", "entrada", "reparto qkv", "atención", "salida", "suma mezcla", "entrada FFN", "puerta FFN", "salida FFN", "suma FFN", "tokens"};
        return names[stage];
    }
    void advance(Tile &t) override {
        const Layer *l = t.layer < int(layers.size()) ? &layers[t.layer] : nullptr;
        switch (t.stage) {
        case Patch: start(t, Enter); break;
        case Enter:
            if (l) { multiply_then(t, *l->qkv.w, Split); break; }
            give_back(t);
            if (--open_tiles) break;
            cut(P / kJoin);                         // desde aquí las filas son tokens
            open_tiles = int(tiles.size());
            for (auto &w : tiles) start(*w, Merge);
            break;
        case Split:
            give_back(t);
            if (++splits < int(tiles.size())) break;
            splits = 0;
            for (auto &w : tiles) start(*w, Attend);
            break;
        case Attend: start(t, Leave); break;
        case Leave: multiply_then(t, *l->out.w, Add); break;
        case Add: start(t, Post); break;
        case Post: multiply_then(t, *l->ffn.w, Gate); break;
        case Gate: start(t, Down); break;
        case Down: multiply_then(t, *l->down.w, Sum); break;
        case Sum: ++t.layer; start(t, Enter); break;
        case Merge:
            give_back(t);
            if (--open_tiles == 0) finish();
            break;
        }
    }

    // ---- Etapas ----
    void stage(Tile &t, int i, float *x, std::vector<float> &) override {
        Slot &s = *t.slot;
        const int m0 = i * kStep, m1 = std::min(m0 + kStep, t.rows), n = m1 - m0;
        float *res = h.get() + size_t(t.base + m0) * D;
        const auto wide = [&](int r, int width) { return s.wide.get() + size_t(r) * width; };
        const auto quantize = [&](const Linear &u, float *from) {
            const int k = u.w->shape->K;
            u.in.clip(from, n * k);
            for (int m = m0; m < m1; m += 4) s.quantize(*u.w, from + size_t(m - m0) * k, m, std::min(4, m1 - m));
        };
        // La salida de una mezcla o de una FFN espera en s.wide: su norma necesita la fila entera.
        const auto collect = [&](const Linear &u) {
            for (int c = i * kWide; c < (i + 1) * kWide; c += 128) for (int r = 0; r < t.rows; ++r) {
                s.read(*u.w, r, c, 128, wide(r, D) + c);
                u.out[0].clip(wide(r, D) + c, 128);
            }
        };
        const auto add_up = [&](const std::vector<float> &norm) {
            for (int r = 0; r < n; ++r) { rms_norm(wide(m0 + r, D), norm.data(), x, D, eps); add(res + size_t(r) * D, x, D); }
        };
        const auto normalize = [&](const std::vector<float> &norm) { for (int r = 0; r < n; ++r) rms_norm(res + size_t(r) * D, norm.data(), x + size_t(r) * D, D, eps); };
        switch (t.stage) {
        case Patch:
            for (int r = 0; r < n; ++r) cut_out(t.base + m0 + r, x + size_t(r) * kPixels);
            mul_f32(patch.data(), kPixels, D, x, n, res, D);
            for (int r = 0; r < n; ++r) {
                int px, py;
                where(t.base + m0 + r, px, py);
                add(res + size_t(r) * D, &place_x[size_t(px) * D], D);
                add(res + size_t(r) * D, &place_y[size_t(py) * D], D);
            }
            break;
        case Enter:
            if (t.layer) add_up(layers[t.layer - 1].after2);
            if (t.layer == int(layers.size())) break;
            normalize(layers[t.layer].n1);
            quantize(layers[t.layer].qkv, x);
            break;
        case Split: {
            const Layer &l = layers[t.layer];
            const size_t head = i * room, side = t.layer % 2 * room * heads + head + t.base;
            const Group &g = groups[t.index];
            int8_t *small = reinterpret_cast<int8_t *>(x + kRows * d);
            for (int j = 0; j < 3; ++j) {
                s.read_rows(*l.qkv.w, t.rows, j * D + i * d, d, x, d);
                l.qkv.out[j].clip(x, t.rows * d);
                for (int r = 0; r < t.rows; ++r) {
                    float *v = x + size_t(r) * d;
                    rms_norm(v, j == 0 ? l.nq.data() : j == 1 ? l.nk.data() : nullptr, v, d, eps);
                    if (j == 2) continue;
                    // La primera mitad de la cabeza gira con la columna del parche y la segunda con la fila.
                    int at[2];
                    where(t.base + r, at[0], at[1]);
                    for (int a = 0; a < 2; ++a) rotate(v + a * d / 2, &cs[size_t(at[a]) * d / 4], &sn[size_t(at[a]) * d / 4], d / 4);
                    if (j == 0) q_scale[head + t.base + r] = to_int8(v, 1, d, Q.get() + (head + t.base + r) * d);
                }
                if (j == 0) continue;
                (j == 1 ? k_scale : v_scale)[scale_of(t.layer, i) + t.index] = to_int8(x, t.rows, d, small);
                if (j == 1) pack_keys(small, g, d, K.get() + side * d);
                else pack_values(small, g, d, V.get() + side * d);
            }
            break;
        }
        case Attend: {
            const size_t head = i * room, side = t.layer % 2 * room * heads + head;
            attend_int8(Q.get() + (head + t.base) * d, q_scale.data() + head + t.base, t.rows, K.get() + side * d, k_scale.data() + scale_of(t.layer, i),
                        V.get() + side * d, v_scale.data() + scale_of(t.layer, i), groups.data(), int(groups.size()), d, s.wide.get() + i * d, D);
            break;
        }
        case Leave: quantize(layers[t.layer].out, wide(m0, D)); break;
        case Add: collect(layers[t.layer].out); break;
        case Post:
            add_up(layers[t.layer].after1);
            normalize(layers[t.layer].n2);
            quantize(layers[t.layer].ffn, x);
            break;
        case Gate: {
            const Linear &u = layers[t.layer].ffn;
            float gate[128], up[128];
            for (int c = i * kWide; c < (i + 1) * kWide; c += 128) for (int r = 0; r < t.rows; ++r) {
                s.read(*u.w, r, c, 128, gate);
                s.read(*u.w, r, F + c, 128, up);
                u.out[0].clip(gate, 128);
                u.out[1].clip(up, 128);
                gelu(gate, 128);
                float *to = wide(r, F) + c;
                for (int k = 0; k < 128; ++k) to[k] = gate[k] * up[k];
            }
            break;
        }
        case Down: quantize(layers[t.layer].down, wide(m0, F)); break;
        case Sum: collect(layers[t.layer].down); break;
        case Merge:
            for (int r = 0; r < n; ++r) {
                float *y = x + size_t(r) * D;
                std::fill_n(y, D, 0.f);
                for (int p = 0; p < kJoin; ++p) add(y, h.get() + (size_t(t.base + m0 + r) * kJoin + p) * D, D);
                for (int k = 0; k < D; ++k) y[k] *= std::sqrt(float(D)) / kJoin;
                rms_norm(y, nullptr, y, D, eps);
            }
            mul_f32(project.data(), D, E, x, n, result + size_t(t.base + m0) * E, E);
            break;
        }
    }

    // Píxeles de un parche: [canal][fila][columna], de -1 a 1.
    void cut_out(int p, float *x) const {
        int px, py;
        where(p, px, py);
        const size_t line = size_t(across) * kSide * 3;
        const uint8_t *from = pixels + size_t(py) * kSide * line + size_t(px) * kSide * 3;
        for (int c = 0; c < 3; ++c) for (int y = 0; y < kSide; ++y) for (int j = 0; j < kSide; ++j) *x++ = from[y * line + j * 3 + c] * (2 / 255.f) - 1;
    }

public:
    static constexpr int kToken = kAcross * kSide;   // lado en píxeles de lo que cubre un token
    static constexpr int kLeast = 70, kMost = 1120, kUsual = 280;   // tokens por imagen con los que se entrenó
    using Runner::stats;

    // budget: bytes de memoria de la NPU. longest: tokens de la imagen más grande. width: valores por
    // token. available: RAM que se puede usar, o 0 si no se sabe.
    Vision(const std::string &path, int threads, uint64_t budget, int longest, int width, uint64_t available) : Runner(path, "clip.vision.", threads, 1), E(width) {
        const auto *g = file.get();
        const auto kind = gguf_find_key(g, "clip.vision.projector_type");
        require(kind >= 0 && !std::strcmp(gguf_get_val_str(g, kind), "gemma4v") && file.number("projection_dim") == E, "el archivo de imágenes no es el de Gemma 4 E2B");
        D = file.number("embedding_length"); F = file.number("feed_forward_length"); heads = file.number("attention.head_count");
        eps = file.real("attention.layer_norm_epsilon");
        d = D / heads;
        require(file.number("patch_size") == kSide && !file.has("v.std_bias") && D % 256 == 0 && F % 256 == 0 && D == heads * d && d % 16 == 0 && d <= 256, "dimensiones de imagen no admitidas");
        const auto range = [&](const std::string &name) {
            Range r;
            if (file.has(name + "_min")) r.least = file.vector(name + "_min", {1})[0];
            if (file.has(name + "_max")) r.most = file.vector(name + "_max", {1})[0];
            return r;
        };
        const auto linear = [&](const std::string &label, const std::string &b, std::initializer_list<const char *> names, int in, int out) {
            std::vector<std::pair<std::string, int>> parts;
            Linear u;
            for (const char *name : names) {
                parts.push_back({b + name + ".weight", out});
                const auto r = range(b + name + ".input");
                if (u.out.empty()) u.in = r;
                require(!(r != u.in), b + name + ": rango de entrada inesperado");
                u.out.push_back(range(b + name + ".output"));
            }
            u.w = unit(label, in, parts);
            return u;
        };
        layers.resize(std::min(setting("EDGE_LAYERS", 1000), file.number("block_count")));
        for (size_t i = 0; i < layers.size(); ++i) {
            auto &l = layers[i];
            const auto b = "v.blk." + std::to_string(i) + ".";
            l.qkv = linear("imagen qkv", b, {"attn_q", "attn_k", "attn_v"}, D, D);
            l.out = linear("imagen attn_out", b, {"attn_out"}, D, D);
            l.ffn = linear("imagen ffn", b, {"ffn_gate", "ffn_up"}, D, F);
            l.down = linear("imagen down", b, {"ffn_down"}, F, D);
            l.down.w->edges = 16;                   // tras la puerta hay más valores extremos
            l.n1 = file.vector(b + "ln1.weight", {D}); l.after1 = file.vector(b + "attn_post_norm.weight", {D});
            l.n2 = file.vector(b + "ln2.weight", {D}); l.after2 = file.vector(b + "ffn_post_norm.weight", {D});
            l.nq = file.vector(b + "attn_q_norm.weight", {d}); l.nk = file.vector(b + "attn_k_norm.weight", {d});
        }
        patch = file.floats("v.patch_embd.weight", {kSide, kSide, 3, D});
        project = file.floats("mm.input_projection.weight", {D, E});
        // La tabla de posiciones ocupa 60 MiB y una imagen usa pocas filas: se leen con ella.
        const auto id = file.find("v.position_embd.weight", {D});
        reach = int(gguf_get_tensor_ne(g, id)[1]);
        require(file.type(id) == GGML_TYPE_F32 && gguf_get_tensor_ne(g, id)[2] == 2, "posiciones de imagen no admitidas");
        places = file.where(id);

        const uint64_t need = footprint() + uint64_t(longest) * kJoin * (9 * D + 4 * heads) + (32 << 20);
        require(!available || need <= available, "RAM insuficiente para las imágenes: hacen falta " + std::to_string(need >> 20) + " MiB y se pueden usar " + std::to_string(available >> 20) + " MiB");
        prepare(budget, std::max(size_t(kStep) * std::max(F, kPixels), size_t(kRows) * 2 * d));
    }
    ~Vision() override { stop(); }

    // Imagen RGB de lados múltiplos de kToken. to recibe un token por cuadrado de ese lado, por filas.
    void read(const uint8_t *rgb, int width, int height, float *to) {
        require(width > 0 && height > 0 && width % kToken == 0 && height % kToken == 0 && std::max(width, height) <= reach * kSide, "tamaño de imagen no válido");
        pixels = rgb;
        result = to;
        across = width / kSide;
        down = height / kSide;
        P = across * down;
        cut(P);
        groups.clear();
        for (auto &t : tiles) groups.push_back({t->base, t->rows, kSizes[t->size]});
        k_scale.resize(2 * heads * groups.size());
        v_scale.resize(k_scale.size());
        if (const size_t size = P + kGroup; size > room) {
            room = size;
            h = buffer<float>(size * D);
            Q = buffer<int8_t>(size * D);
            K = buffer<int8_t>(2 * size * D);
            V = buffer<int8_t>(2 * size * D);
            q_scale.resize(size * heads);
        }
        place_x.resize(size_t(across) * D);
        place_y.resize(size_t(down) * D);
        file.fetch(place_x.data(), place_x.size() * 4, places);
        file.fetch(place_y.data(), place_y.size() * 4, places + uint64_t(reach) * D * 4);
        const int turns = d / 4, longest = std::max(across, down);
        cs.resize(size_t(longest) * turns);
        sn.resize(cs.size());
        for (int p = 0; p < longest; ++p) for (int i = 0; i < turns; ++i) {
            const float angle = p * std::pow(100.f, -float(i) / turns);
            cs[size_t(p) * turns + i] = std::cos(angle);
            sn[size_t(p) * turns + i] = std::sin(angle);
        }
        splits = 0;
        open_tiles = int(tiles.size());
        run(Patch);
    }
};
} // namespace edge::gemma4
