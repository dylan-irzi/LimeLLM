// Codificador de imágenes de Qwen3.5: convierte los píxeles en los tokens que lee model.hpp.
//
// La imagen se corta en parches de 16 x 16. Cada parche recorre un transformador en el que todos
// se atienden entre sí, y al final cada cuadrado de 2 x 2 parches da un token. Las teselas son
// grupos de parches y solo se esperan en la atención de cada capa (ver runner.hpp).
#pragma once
#include "attention.hpp"
#include "runner.hpp"

namespace edge::qwen35 {
class Vision : Runner {
    // Add, Gelu, Sum, Bend y Out leen un producto por columnas. Split y Attend van por cabezas y el resto por filas.
    enum Stage { Patch, Enter, Split, Attend, Leave, Add, Post, Gelu, Down, Sum, Merge, Bend, Project, Out };
    static constexpr int kSide = 16, kPixels = 3 * kSide * kSide, kJoin = 4;    // lado del parche, sus valores y parches por token

    // Matriz con sesgo.
    struct Linear { Unit *w{}; std::vector<float> b; };
    struct Layer { Linear qkv, out, up, down; std::vector<float> n1, b1, n2, b2; };

    int D = 0, F = 0, heads = 0, d = 0, E = 0, grid = 0;
    float eps = 0, mean[3], spread[3];
    std::vector<Layer> layers;
    Linear join, project;
    std::vector<float> patch, patch_b, places, last_n, last_b;

    // ---- Imagen en curso ----
    int P = 0, across = 0, down = 0;                // parches: total, por fila y por columna
    const uint8_t *pixels{};
    float *result{};
    size_t room = 0;
    Buffer<float> h;
    Buffer<int8_t> Q, K, V;                         // K y V por duplicado, como en model.hpp
    std::vector<Group> groups;                      // los parches de cada tesela
    std::vector<float> q_scale, k_scale, v_scale;   // por cabeza y parche la de Q, por cabeza y grupo las otras
    std::vector<float> cs, sn;                      // giro de cada parche
    int splits = 0, open_tiles = 0;

    // Los parches van por cuadrados de 2 x 2.
    void where(int p, int &x, int &y) const {
        const int square = p / kJoin, wide = across / 2;
        x = square % wide * 2 + p % 2;
        y = square / wide * 2 + p % kJoin / 2;
    }

    size_t scale_of(int layer, int head) const { return (layer % 2 * heads + head) * groups.size(); }

    // ---- Orden de las etapas ----
    int pieces(const Tile &t) const override {
        switch (t.stage) {
        case Add: case Sum: return D / kWide;
        case Gelu: return F / kWide;
        case Bend: return kJoin * D / kWide;
        case Out: return E / kWide;
        case Split: case Attend: return heads;
        default: return (t.rows + kStep - 1) / kStep;
        }
    }
    int urgency(const Tile &t) const override {
        switch (t.stage) {
        case Patch: case Attend: return 3;
        case Split: return 2;
        case Add: case Gelu: case Sum: case Bend: return 1;
        case Out: return 4;
        default: return 0;
        }
    }
    const char *name(int stage) const override {
        static const char *names[] = {"parches", "entrada", "reparto qkv", "atención", "salida", "suma mezcla", "entrada FFN", "GELU", "salida FFN", "suma FFN", "unión", "GELU unión", "proyección", "tokens"};
        return names[stage];
    }
    void advance(Tile &t) override {
        const Layer *l = t.layer < int(layers.size()) ? &layers[t.layer] : nullptr;
        switch (t.stage) {
        case Patch: start(t, Enter); break;
        case Enter: multiply_then(t, *l->qkv.w, Split); break;
        case Split:
            give_back(t);
            if (++splits < int(tiles.size())) break;
            splits = 0;
            for (auto &w : tiles) start(*w, Attend);
            break;
        case Attend: start(t, Leave); break;
        case Leave: multiply_then(t, *l->out.w, Add); break;
        case Add: start(t, Post); break;
        case Post: multiply_then(t, *l->up.w, Gelu); break;
        case Gelu: start(t, Down); break;
        case Down: multiply_then(t, *l->down.w, Sum); break;
        case Sum:
            if (++t.layer < int(layers.size())) { start(t, Enter); break; }
            give_back(t);
            if (--open_tiles) break;
            cut(P / kJoin);                         // desde aquí las filas son tokens
            open_tiles = int(tiles.size());
            for (auto &w : tiles) start(*w, Merge);
            break;
        case Merge: multiply_then(t, *join.w, Bend); break;
        case Bend: start(t, Project); break;
        case Project: multiply_then(t, *project.w, Out); break;
        case Out:
            give_back(t);
            if (--open_tiles == 0) finish();
            break;
        }
    }

    // ---- Etapas ----
    void stage(Tile &t, int i, float *x, std::vector<float> &) override {
        Slot &s = *t.slot;
        const Layer &l = layers[std::min(t.layer, int(layers.size()) - 1)];
        const int m0 = i * kStep, m1 = std::min(m0 + kStep, t.rows), n = m1 - m0;
        float *top = h.get() + size_t(t.base) * D, *res = top + size_t(m0) * D;
        auto quantize = [&](const Linear &u, float *from) {
            for (int m = m0; m < m1; m += 4) s.quantize(*u.w, from + size_t(m - m0) * u.w->shape->K, m, std::min(4, m1 - m));
        };
        // Columnas del trozo i de un producto, con su sesgo.
        auto columns = [&](const Linear &u, auto &&use) {
            float y[128];
            for (int c = i * kWide; c < (i + 1) * kWide; c += 128) for (int r = 0; r < t.rows; ++r) {
                s.read(*u.w, r, c, 128, y);
                add(y, u.b.data() + c, 128);
                use(r, c, y);
            }
        };
        auto sum = [&](int r, int c, float *y) { add(top + size_t(r) * D + c, y, 128); };
        auto bend = [&](int width) { return [&, width](int r, int c, float *y) { gelu(y, 128); std::memcpy(s.wide.get() + size_t(r) * width + c, y, sizeof(float) * 128); }; };
        switch (t.stage) {
        case Patch: {
            for (int r = 0; r < n; ++r) cut_out(t.base + m0 + r, x + size_t(r) * kPixels);
            mul_f32(patch.data(), kPixels, D, x, n, res, D);
            for (int r = 0; r < n; ++r) { add(res + size_t(r) * D, patch_b.data(), D); place(t.base + m0 + r, res + size_t(r) * D); }
            break;
        }
        case Enter:
            for (int r = 0; r < n; ++r) layer_norm(res + size_t(r) * D, l.n1.data(), l.b1.data(), x + size_t(r) * D, D, eps);
            quantize(l.qkv, x);
            break;
        case Split: {
            const size_t head = i * room, side = t.layer % 2 * room * heads + head + t.base;
            const Group &g = groups[t.index];
            int8_t *small = reinterpret_cast<int8_t *>(x + kRows * d);
            for (int j = 0; j < 3; ++j) {
                s.read_rows(*l.qkv.w, t.rows, j * D + i * d, d, x, d);
                for (int r = 0; r < t.rows; ++r) {
                    const size_t p = t.base + r;
                    float *from = x + size_t(r) * d;
                    add(from, l.qkv.b.data() + j * D + i * d, d);
                    if (j < 2) rotate(from, cs.data() + p * d / 2, sn.data() + p * d / 2, d / 2);
                    if (j == 0) q_scale[head + p] = to_int8(from, 1, d, Q.get() + (head + p) * d) / std::sqrt(float(d));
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
        case Leave: quantize(l.out, s.wide.get() + size_t(m0) * D); break;
        case Add: columns(l.out, sum); break;
        case Post:
            for (int r = 0; r < n; ++r) layer_norm(res + size_t(r) * D, l.n2.data(), l.b2.data(), x + size_t(r) * D, D, eps);
            quantize(l.up, x);
            break;
        case Gelu: columns(l.up, bend(F)); break;
        case Down: quantize(l.down, s.wide.get() + size_t(m0) * F); break;
        case Sum: columns(l.down, sum); break;
        case Merge:
            for (int r = 0; r < n * kJoin; ++r) layer_norm(h.get() + (size_t(t.base + m0) * kJoin + r) * D, last_n.data(), last_b.data(), x + size_t(r) * D, D, eps);
            quantize(join, x);
            break;
        case Bend: columns(join, bend(kJoin * D)); break;
        case Project: quantize(project, s.wide.get() + size_t(m0) * kJoin * D); break;
        case Out: columns(project, [&](int r, int c, float *y) { std::memcpy(result + size_t(t.base + r) * E + c, y, sizeof(float) * 128); }); break;
        }
    }

    // Píxeles de un parche: [canal][fila][columna], normalizados.
    void cut_out(int p, float *x) const {
        int px, py;
        where(p, px, py);
        const size_t line = size_t(across) * kSide * 3;
        const uint8_t *from = pixels + size_t(py) * kSide * line + size_t(px) * kSide * 3;
        for (int c = 0; c < 3; ++c) for (int y = 0; y < kSide; ++y) for (int j = 0; j < kSide; ++j)
            *x++ = (from[y * line + j * 3 + c] / 255.f - mean[c]) / spread[c];
    }
    // Suma la posición del parche: una tabla de grid x grid estirada a la forma de la imagen.
    void place(int p, float *y) const {
        int at[2], next[2];
        float part[2];
        where(p, at[0], at[1]);
        for (int i = 0; i < 2; ++i) {
            const int size = i ? down : across;
            const float v = at[i] / (float(size - 1) / (grid - 1));
            at[i] = std::clamp(int(v), 0, grid - 1);
            next[i] = std::min(at[i] + 1, grid - 1);
            part[i] = std::clamp(v - at[i], 0.f, 1.f);
        }
        const float *a = &places[(size_t(at[1]) * grid + at[0]) * D], *b = &places[(size_t(at[1]) * grid + next[0]) * D];
        const float *c = &places[(size_t(next[1]) * grid + at[0]) * D], *e = &places[(size_t(next[1]) * grid + next[0]) * D];
        const float wa = (1 - part[0]) * (1 - part[1]), wb = part[0] * (1 - part[1]), wc = (1 - part[0]) * part[1], we = part[0] * part[1];
        for (int i = 0; i < D; ++i) y[i] += a[i] * wa + b[i] * wb + c[i] * wc + e[i] * we;
    }

public:
    static constexpr int kToken = 2 * kSide;        // lado en píxeles de lo que cubre un token
    int least = 0, most = 0;                        // píxeles que admite
    using Runner::stats;

    // budget, longest y available: como en model.hpp, con longest en tokens de una imagen. width: valores por token.
    Vision(const std::string &path, int threads, uint64_t budget, int longest, int width, uint64_t available) : Runner(path, "clip.vision.", threads, 1), E(width) {
        const auto *g = file.get();
        const auto kind = gguf_find_key(g, "clip.projector_type");
        require(kind >= 0 && !std::strcmp(gguf_get_val_str(g, kind), "qwen3vl_merger"), "el archivo de imágenes no es de este modelo");
        D = file.number("embedding_length"); F = file.number("feed_forward_length"); heads = file.number("attention.head_count");
        eps = file.real("attention.layer_norm_epsilon");
        least = file.number("image_min_pixels"); most = file.number("image_max_pixels");
        d = D / heads;
        require(file.number("patch_size") == kSide && file.number("spatial_merge_size") == 2 && file.number("projection_dim") == E &&
                D % 256 == 0 && F % 256 == 0 && E % 256 == 0 && D == heads * d && d % 16 == 0 && d <= 256, "dimensiones de imagen no admitidas");
        if (const auto deep = gguf_find_key(g, "clip.vision.is_deepstack_layers"); deep >= 0)
            for (size_t i = 0; i < gguf_get_arr_n(g, deep); ++i) require(!static_cast<const int8_t *>(gguf_get_arr_data(g, deep))[i], "deepstack no admitido");
        for (int i = 0; i < 3; ++i) {
            mean[i] = static_cast<const float *>(gguf_get_arr_data(g, file.key("image_mean")))[i];
            spread[i] = static_cast<const float *>(gguf_get_arr_data(g, file.key("image_std")))[i];
        }
        auto linear = [&](const std::string &label, const std::string &name, int in, int out) { return Linear{unit(label, in, {{name + ".weight", out}}), file.vector(name + ".bias", {out})}; };
        layers.resize(std::min(setting("EDGE_LAYERS", 1000), file.number("block_count")));
        for (size_t i = 0; i < layers.size(); ++i) {
            auto &l = layers[i];
            const auto b = "v.blk." + std::to_string(i) + ".";
            l.qkv = linear("imagen qkv", b + "attn_qkv", D, 3 * D);
            l.out = linear("imagen attn_out", b + "attn_out", D, D);
            l.up = linear("imagen up", b + "ffn_up", D, F);
            l.down = linear("imagen down", b + "ffn_down", F, D);
            // Aquí hay más valores extremos que en el texto, sobre todo tras GELU.
            l.out.w->edges = l.up.w->edges = 16;
            l.down.w->edges = 32;
            l.n1 = file.vector(b + "ln1.weight", {D}); l.b1 = file.vector(b + "ln1.bias", {D});
            l.n2 = file.vector(b + "ln2.weight", {D}); l.b2 = file.vector(b + "ln2.bias", {D});
        }
        join = linear("imagen unión", "mm.0", kJoin * D, kJoin * D);
        project = linear("imagen proyección", "mm.2", kJoin * D, E);
        last_n = file.vector("v.post_ln.weight", {D}); last_b = file.vector("v.post_ln.bias", {D});
        // Una imagen fija hace de sus dos fotogramas, así que las dos mitades del filtro se suman.
        patch = file.floats("v.patch_embd.weight", {kSide, kSide, 3, D});
        const auto second = file.floats("v.patch_embd.weight.1", {kSide, kSide, 3, D});
        for (size_t i = 0; i < patch.size(); ++i) patch[i] += second[i];
        patch_b = file.vector("v.patch_embd.bias", {D});
        places = file.floats("v.position_embd.weight", {D});
        grid = int(std::lround(std::sqrt(places.size() / D)));
        require(grid > 1 && size_t(grid) * grid * D == places.size(), "posiciones de imagen no admitidas");

        const uint64_t need = footprint() + uint64_t(longest) * kJoin * (9 * D + 4 * heads) + (32 << 20);
        require(!available || need <= available, "RAM insuficiente para las imágenes: hacen falta " + std::to_string(need >> 20) + " MiB y se pueden usar " + std::to_string(available >> 20) + " MiB");
        prepare(budget, std::max(size_t(kStep) * std::max({F, kJoin * D, kPixels}), size_t(kRows) * 2 * d));
    }
    ~Vision() override { stop(); }

    // Imagen RGB de lados múltiplos de kToken. to recibe un token por cuadrado de ese lado, por filas.
    void read(const uint8_t *rgb, int width, int height, float *to) {
        require(width > 0 && height > 0 && width % kToken == 0 && height % kToken == 0 && width + height > 2 * kToken, "tamaño de imagen no válido");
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
        // La mitad de los ángulos gira con la fila del parche y la otra con la columna.
        const int turns = d / 2;
        cs.resize(size_t(P) * turns);
        sn.resize(size_t(P) * turns);
        for (int p = 0; p < P; ++p) {
            int at[2];
            where(p, at[1], at[0]);
            for (int i = 0; i < turns; ++i) {
                const float angle = at[i / (turns / 2)] * std::pow(10000.f, -float(i % (turns / 2)) / (turns / 2));
                cs[size_t(p) * turns + i] = std::cos(angle);
                sn[size_t(p) * turns + i] = std::sin(angle);
            }
        }
        splits = 0;
        open_tiles = int(tiles.size());
        run(Patch);
    }
};
} // namespace edge::qwen35
