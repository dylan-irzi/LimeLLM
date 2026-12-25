// Lectura completa de un texto con Qwen3.5 (SenseNova-Decision) en NPU y CPU, sin grafo de
// llama.cpp. Solo la pasada de entrada: el modelo no genera texto. Parte del texto pueden ser
// imágenes ya codificadas por vision.hpp.
//
// Las teselas recorren las capas unas detrás de otras (ver runner.hpp). Gated DeltaNet necesita
// el estado de la tesela anterior y la atención completa, una capa de cada cuatro, las necesita
// todas.
#pragma once
#include "runner.hpp"

namespace edge::qwen35 {
// Imagen codificada que ocupa w * h posiciones del texto desde at.
struct Picture { int at, w, h; const float *rows; };

class Model : Runner {
    static constexpr int S = 128;                   // lado del estado de DeltaNet
    static constexpr int kCorners = 7;              // las cuatro marcas de una caja, con saltos de línea entre ellas
    // Sum, Add, Gate y Split leen un producto por columnas. El resto va por filas o por cabezas.
    enum Stage { Sum, Enter, Mix, Leave, Split, Attend, Add, Post, Gate, Down, Score };

    struct Layer {
        bool delta = false;
        int live = 0;                               // estado de DeltaNet que usa
        int side = 0;                               // copia de K y V que usa
        Unit *in{}, *out{}, *gate_up{}, *down{};
        std::vector<float> norm, post_norm, conv, dt, a, mix_norm, q_norm, k_norm;
        std::vector<uint16_t> ba;
    };
    // Cabeza que da un número entre 0 y 1 a partir de slots posiciones del texto.
    struct Head {
        int slots = 0, width = 0;
        std::vector<float> norm, norm_b, in_b, out_b;
        std::vector<uint16_t> in, out;
    };

    // ---- Modelo ----
    int D = 0, F = 0, heads = 0, kv_heads = 0, d = 0, v_heads = 0, k_heads = 0, classes = 0, rot = 0;
    float eps = 0, base = 0;
    std::vector<Layer> layers;
    std::vector<float> out_norm;
    std::vector<uint16_t> cls;
    Head corner, trust;
    ggml_type embd_type{};
    uint64_t embd_offset = 0, vocab = 0;

    // ---- Pregunta en curso ----
    int T = 0, tail = 1;                            // tokens y cuántos del final interesan
    // K y V van por duplicado: una tesela puede escribir los de la siguiente capa de atención
    // cuando otras aún leen los de la anterior. Más no se separan, porque en cada una se esperan.
    Buffer<float> h, K, V, cs, sn;
    Buffer<half> Q, G;
    int room = 0;
    std::vector<float> turn_cs, turn_sn;            // giro de cada posición
    Buffer<float> state, past;                      // por capa viva: [cabeza][S][S] y [3][canales]
    std::vector<float> logits;
    std::vector<int> mixed;                         // teselas que ya pasaron Mix, por capa
    std::vector<Tile *> parked;
    int splits = 0, open_tiles = 0;

    // ---- Orden de las etapas ----
    int pieces(const Tile &t) const override {
        switch (t.stage) {
        case Sum: case Add: return D / kWide;
        case Gate: return F / kWide;
        case Split: return heads + kv_heads;
        case Mix: return k_heads;
        case Attend: return heads;
        case Score: return 1;
        default: return (t.rows + kStep - 1) / kStep;
        }
    }
    int urgency(const Tile &t) const override {
        switch (t.stage) {
        case Enter: case Leave: case Post: case Down: return 0;
        case Sum: case Add: case Gate: return 1;
        case Attend: return 4;
        default: return 2;
        }
    }
    const char *name(int stage) const override {
        static const char *names[] = {"suma FFN", "entrada", "DeltaNet", "salida", "reparto qkv", "atención", "suma mezcla", "entrada FFN", "SwiGLU", "salida FFN", "clases"};
        return names[stage];
    }
    bool hold(Tile &t) override {
        if (t.stage != Mix || mixed[t.layer] == t.index) return false;
        parked.push_back(&t);
        return true;
    }
    void advance(Tile &t) override {
        if (t.stage == Sum) { start(t, t.layer == int(layers.size()) ? Score : Enter); return; }
        if (t.stage == Score) {
            give_back(t);
            if (--open_tiles == 0) finish();
            return;
        }
        Layer &l = layers[t.layer];
        switch (t.stage) {
        case Enter: multiply_then(t, *l.in, l.delta ? Mix : Split); break;
        case Mix:
            ++mixed[t.layer];
            for (size_t i = 0; i < parked.size(); ++i) if (parked[i]->layer == t.layer && parked[i]->index == mixed[t.layer]) {
                Tile *p = parked[i];
                parked.erase(parked.begin() + i);
                start(*p, Mix);
                break;
            }
            start(t, Leave);
            break;
        case Leave: multiply_then(t, *l.out, Add); break;
        case Add: start(t, Post); break;
        case Post: multiply_then(t, *l.gate_up, Gate); break;
        case Gate: start(t, Down); break;
        case Down: ++t.layer; multiply_then(t, *l.down, Sum); break;
        case Split:
            give_back(t);
            if (++splits < int(tiles.size())) break;
            splits = 0;
            if (t.layer + 1 == int(layers.size())) {        // a partir de aquí solo cuentan los últimos tokens
                tiles.resize(1);
                tiles[0]->base = T - tail;
                tiles[0]->rows = tail;
                tiles[0]->size = 0;
                open_tiles = 1;
            }
            for (auto &w : tiles) start(*w, Attend);
            break;
        case Attend: start(t, Leave); break;
        default: break;
        }
    }

    // ---- Etapas ----
    void stage(Tile &t, int i, float *x, std::vector<float> &work) override {
        Slot &s = *t.slot;
        Layer &l = layers[std::min(t.layer, int(layers.size()) - 1)];
        const int m0 = i * kStep, m1 = std::min(m0 + kStep, t.rows), n = m1 - m0;
        float *top = h.get() + size_t(t.base) * D, *res = top + size_t(m0) * D;
        auto quantize = [&](Unit &u, float *from) {
            for (int m = m0; m < m1; m += 4) s.quantize(u, from + size_t(m - m0) * u.shape->K, m, std::min(4, m1 - m));
        };
        switch (t.stage) {
        case Sum: case Add: {
            Unit &u = t.stage == Add ? *l.out : *layers[t.layer - 1].down;
            float y[128];
            for (int c = i * kWide; c < (i + 1) * kWide; c += 128) for (int r = 0; r < t.rows; ++r) { s.read(u, r, c, 128, y); add(top + size_t(r) * D + c, y, 128); }
            break;
        }
        case Enter:
            for (int r = 0; r < n; ++r) rms_norm(res + size_t(r) * D, l.norm.data(), x + size_t(r) * D, D, eps);
            if (l.delta) npu::mul_bf16(l.ba.data(), D, 0, 64, x, n, s.ba[m0], 64);
            quantize(*l.in, x);
            break;
        case Mix: mix(t, l, i, x); break;
        case Leave: quantize(*l.out, s.wide.get() + size_t(m0) * l.out->shape->K); break;
        case Split: {
            const int qn = heads * d, rows = t.rows;
            auto turn = [&](float *y, int r, const float *norm) {
                rms_norm(y, norm, y, d, eps);
                rotate(y, cs.get() + size_t(t.base + r) * rot, sn.get() + size_t(t.base + r) * rot, rot);
            };
            if (i < heads) {
                s.read_rows(*l.in, rows, 2 * i * d, 2 * d, x, 2 * d);
                for (int r = 0; r < rows; ++r) {
                    float *y = x + size_t(r) * 2 * d;
                    turn(y, r, l.q_norm.data());
                    half *q = Q.get() + (size_t(t.base + r) * heads + i) * d, *g = G.get() + (size_t(t.base + r) * heads + i) * d;
                    for (int j = 0; j < d; ++j) { q[j] = half(y[j]); g[j] = half(y[d + j]); }
                }
            } else {
                const int c = i - heads;
                const size_t at = ((size_t(l.side) * kv_heads + c) * T + t.base) * d;
                float *k = K.get() + at;
                s.read_rows(*l.in, rows, 2 * qn + c * d, d, k, d);
                s.read_rows(*l.in, rows, 2 * qn + (kv_heads + c) * d, d, V.get() + at, d);
                for (int r = 0; r < rows; ++r) turn(k + size_t(r) * d, r, l.k_norm.data());
            }
            break;
        }
        case Attend: {
            const int width = heads * d;
            const size_t at = (size_t(l.side) * kv_heads + i / (heads / kv_heads)) * T * d;
            for (int r = 0; r < t.rows; ++r) { const half *q = Q.get() + (size_t(t.base + r) * heads + i) * d; for (int j = 0; j < d; ++j) x[r * d + j] = q[j]; }
            float *y = s.wide.get() + i * d;
            if (work.size() < size_t(kRows) * (T + 3)) work.resize(size_t(kRows) * (T + 3));
            attend(x, t.rows, K.get() + at, V.get() + at, T, d, 1 / std::sqrt(float(d)), y, width, work.data());
            for (int r = 0; r < t.rows; ++r) {
                const half *g = G.get() + (size_t(t.base + r) * heads + i) * d;
                for (int j = 0; j < d; ++j) x[j] = g[j];
                mul_sigmoid(y + size_t(r) * width, x, d);
            }
            break;
        }
        case Post:
            for (int r = 0; r < n; ++r) rms_norm(res + size_t(r) * D, l.post_norm.data(), x + size_t(r) * D, D, eps);
            quantize(*l.gate_up, x);
            break;
        case Gate:
            for (int c = i * kWide; c < (i + 1) * kWide; c += 128) for (int r = 0; r < t.rows; ++r) {
                float up[128], *g = s.wide.get() + size_t(r) * F + c;
                s.read(*l.gate_up, r, c, 128, g);
                s.read(*l.gate_up, r, F + c, 128, up);
                silu(g, 128);
                for (int j = 0; j < 128; ++j) g[j] *= up[j];
            }
            break;
        case Down: quantize(*l.down, s.wide.get() + size_t(m0) * F); break;
        case Score:
            if (t.base + t.rows != T) break;
            if (tail == kCorners) { locate(x); break; }
            rms_norm(h.get() + size_t(T - 1) * D, out_norm.data(), x, D, eps);
            npu::mul_bf16(cls.data(), D, 0, classes, x, 1, logits.data(), classes);
            break;
        default: break;
        }
    }

    // Los cuatro bordes de una caja y la confianza en ella.
    void locate(float *x) {
        std::vector<float> y(4 * size_t(D)), z(corner.width + 3);
        for (int i = 0; i < 4; ++i) rms_norm(h.get() + size_t(T - kCorners + 2 * i) * D, out_norm.data(), x + size_t(i) * D, D, eps);
        auto apply = [&](const Head &a, const float *from) {
            for (int i = 0; i < a.slots; ++i) layer_norm(from + size_t(i) * D, a.norm.data(), a.norm_b.data(), y.data() + size_t(i) * D, D, 1e-5f);
            npu::mul_bf16(a.in.data(), a.slots * D, 0, a.width, y.data(), 1, z.data(), a.width);
            float sum = a.out_b[0];
            for (int i = 0; i < a.width; ++i) { const float v = z[i] + a.in_b[i]; sum += v / (1 + std::exp(-v)) * npu::bf16(a.out[i]); }
            return 1 / (1 + std::exp(-sum));
        };
        for (int i = 0; i < 4; ++i) logits[i] = apply(corner, x + size_t(i) * D);
        logits[4] = apply(trust, x);
    }

    // Capa lineal, grupo g: una cabeza de q y k y las v_heads/k_heads de v que la comparten.
    void mix(Tile &t, Layer &l, int g, float *x) {
        Slot &s = *t.slot;
        const int rows = t.rows, channels = (2 * k_heads + v_heads) * S;
        float *raw = x, *q = raw + (kRows + 3) * S, *k = q + kRows * S, *v = k + kRows * S, *y = v + kRows * S;
        // Columnas [c, c + S) de la proyección, convolución causal y silu.
        auto convolve = [&](int c, float *out) {
            float *old = past.get() + size_t(l.live) * 3 * channels + c;
            for (int r = 0; r < 3; ++r) {
                if (t.index) std::memcpy(raw + r * S, old + size_t(r) * channels, S * 4);
                else std::memset(raw + r * S, 0, S * 4);
            }
            s.read_rows(*l.in, rows, c, S, raw + 3 * S, S);
            const float *w[4];
            for (int j = 0; j < 4; ++j) w[j] = l.conv.data() + size_t(j) * channels + c;
            conv4(raw, w, rows, S, out);
            silu(out, rows * S);
            for (int r = 0; r < 3; ++r) std::memcpy(old + size_t(r) * channels, raw + (rows + r) * S, S * 4);
        };
        convolve(g * S, q);
        convolve((k_heads + g) * S, k);
        float decay[kRows], beta[kRows];
        for (int r = 0; r < rows; ++r)
            for (float *row : {q + r * S, k + r * S}) { const float inv = 1 / std::sqrt(dot(row, row, S) + eps); for (int j = 0; j < S; ++j) row[j] *= inv; }
        for (int c = g; c < v_heads; c += k_heads) {
            convolve((2 * k_heads + c) * S, v);
            float *M = state.get() + (size_t(l.live) * v_heads + c) * S * S;
            if (!t.index) std::memset(M, 0, S * S * 4);
            for (int r = 0; r < rows; ++r) {
                const float al = s.ba[r][v_heads + c] + l.dt[c];
                decay[r] = std::exp((al > 20 ? al : std::log1p(std::exp(al))) * l.a[c]);
                beta[r] = 1 / (1 + std::exp(-s.ba[r][c]));
            }
            gated_delta(M, k, q, v, decay, beta, rows, y, S);
            s.read_rows(*l.in, rows, channels + c * S, S, raw, S);
            for (int r = 0; r < rows; ++r) {
                float *out = s.wide.get() + (size_t(r) * v_heads + c) * S;
                for (int j = 0; j < S; ++j) y[r * S + j] *= 0.088388347648f;      // 1/sqrt(128)
                rms_norm(y + r * S, l.mix_norm.data(), out, S, eps);
                mul_silu(out, raw + r * S, S);
            }
        }
    }

    // ---- Carga ----
    void embed(int32_t id, float *y) const {
        std::vector<char> raw(ggml_row_size(embd_type, D));
        file.fetch(raw.data(), raw.size(), embd_offset + uint64_t(id) * raw.size());
        ggml_get_type_traits(embd_type)->to_float(raw.data(), y, D);
    }
    Head head(const std::string &name, int slots) const {
        Head a;
        a.slots = slots;
        a.norm = file.vector(name + ".norm.weight", {D});
        a.norm_b = file.vector(name + ".norm.bias", {D});
        a.in_b = file.vector(name + ".in.bias", {});
        a.width = int(a.in_b.size());
        require(a.width % 4 == 0, name + ": tamaño inesperado");
        a.in = file.halves(name + ".in.weight", {slots * D, a.width});
        a.out = file.halves(name + ".out.weight", {a.width, 1});
        a.out_b = file.vector(name + ".out.bias", {1});
        return a;
    }

public:
    std::vector<std::string> labels;
    using Runner::stats;

    // budget: bytes de memoria de la NPU. Las matrices que no quepan, o todas con 0, van a la CPU.
    // longest: tokens del texto más largo. available: RAM que puede ocupar, 0 si no se sabe.
    Model(const std::string &path, int threads, uint64_t budget, int longest, uint64_t available) : Runner(path, "qwen35.", threads, 0) {
        auto number = [&](const std::string &k) { return file.number(k); };
        D = number("embedding_length"); F = number("feed_forward_length");
        heads = number("attention.head_count"); kv_heads = number("attention.head_count_kv");
        d = number("attention.key_length"); rot = number("rope.dimension_count") / 2;
        v_heads = number("ssm.time_step_rank"); k_heads = number("ssm.group_count");
        eps = file.real("attention.layer_norm_rms_epsilon");
        base = file.real("rope.freq_base");
        const int every = number("full_attention_interval");
        if (gguf_find_key(file.get(), "qwen35.rope.dimension_sections") >= 0) {     // ángulos para orden, fila y columna
            const auto *n = static_cast<const int32_t *>(gguf_get_arr_data(file.get(), file.key("rope.dimension_sections")));
            for (int i = 0; i < 3; ++i) require(n[i] == (rot + 2 - i) / 3, "reparto de posiciones no admitido");
        }
        require(number("ssm.state_size") == S && number("ssm.conv_kernel") == 4 && number("ssm.inner_size") == v_heads * S && v_heads == 32 &&
                D % 256 == 0 && F % 256 == 0 && d % 32 == 0 && d <= 1024 && heads % kv_heads == 0 && number("attention.value_length") == d, "dimensiones no admitidas");
        {
            const auto id = file.key("classifier.output_labels");
            classes = gguf_get_arr_n(file.get(), id);
            for (int i = 0; i < classes; ++i) labels.push_back(gguf_get_arr_str(file.get(), id, i));
        }
        layers.resize(std::min(setting("EDGE_LAYERS", 1000), number("block_count")));     // menos capas: solo para medir
        const int inner = v_heads * S, channels = 2 * k_heads * S + inner;
        int lives = 0;
        for (size_t i = 0; i < layers.size(); ++i) {
            auto &l = layers[i];
            const auto b = "blk." + std::to_string(i) + ".";
            l.delta = (i + 1) % every;
            l.live = i % every;
            l.side = i / every % 2;
            lives = std::max(lives, l.live + l.delta);
            l.norm = file.vector(b + "attn_norm.weight", {D});
            l.post_norm = file.vector(b + "post_attention_norm.weight", {D});
            if (l.delta) {
                l.in = unit("qkvz", D, {{b + "attn_qkv_gate.weight", channels + inner}});
                l.out = unit("ssm_out", inner, {{b + "ssm_out.weight", D}});
                const auto w = file.vector(b + "ssm_conv1d.weight", {4, channels});
                l.conv.resize(w.size());
                for (int c = 0; c < channels; ++c) for (int j = 0; j < 4; ++j) l.conv[size_t(j) * channels + c] = w[size_t(c) * 4 + j];
                l.dt = file.vector(b + "ssm_dt.bias", {v_heads});
                l.a = file.vector(b + "ssm_a", {v_heads});
                l.mix_norm = file.vector(b + "ssm_norm.weight", {S});
                l.ba = file.halves(b + "ssm_beta_alpha.weight", {D, 2 * v_heads});
            } else {
                l.in = unit("qkv", D, {{b + "attn_q.weight", 2 * heads * d}, {b + "attn_k.weight", kv_heads * d}, {b + "attn_v.weight", kv_heads * d}});
                l.out = unit("attn_out", heads * d, {{b + "attn_output.weight", D}});
                l.q_norm = file.vector(b + "attn_q_norm.weight", {d});
                l.k_norm = file.vector(b + "attn_k_norm.weight", {d});
            }
            l.gate_up = unit("gate_up", D, {{b + "ffn_gate.weight", F}, {b + "ffn_up.weight", F}});
            l.down = unit("down", F, {{b + "ffn_down.weight", D}});
        }
        out_norm = file.vector("output_norm.weight", {D});
        cls = file.halves("cls.output.weight", {D, classes});
        logits.resize(std::max(8, (classes + 3) / 4 * 4));
        if (file.has("decision.bbox.in.weight")) { corner = head("decision.bbox", 1); trust = head("decision.bbox_quality", 4); }
        {
            const auto id = file.find("token_embd.weight", {D});
            embd_type = file.type(id);
            embd_offset = file.where(id);
            vocab = gguf_get_tensor_ne(file.get(), id)[1];
            require(ggml_get_type_traits(embd_type)->to_float, "token_embd: tipo no admitido");
        }

        const uint64_t need = footprint() + uint64_t(longest) * (4 * D + 16 * kv_heads * d + 4 * heads * d + 16 * rot + 4 * kRows * threads) + (128 << 20);
        require(!available || need <= available, "RAM insuficiente: hacen falta " + std::to_string(need >> 20) + " MiB y se pueden usar " + std::to_string(available >> 20) + " MiB");
        state = buffer<float>(size_t(lives) * v_heads * S * S);
        past = buffer<float>(size_t(lives) * 3 * channels);
        mixed.resize(layers.size());
        prepare(budget, std::max(size_t(kStep) * std::max(F, D), std::max(size_t(5) * (kRows + 3) * S, size_t(kRows) * 2 * d)));
    }
    ~Model() override { stop(); }

    int width() const { return D; }
    bool boxes() const { return corner.slots; }

    // Puntuaciones de las clases para el último token. Con box, los cuatro bordes de la caja y la
    // confianza: el texto debe terminar en sus cuatro marcas.
    const float *read(const std::vector<int32_t> &tokens, const std::vector<Picture> &pictures = {}, bool box = false) {
        T = int(tokens.size());
        tail = box ? kCorners : 1;
        require(T >= tail, "texto vacío");
        require(!box || boxes(), "el modelo no sabe localizar");
        const size_t row = ggml_row_size(embd_type, D);
        for (auto id : tokens) require(id >= 0 && uint64_t(id) < vocab, "token fuera del vocabulario");
        if (T > room) {
            room = (T + 255) / 256 * 256;
            h = buffer<float>(size_t(room) * D);
            K = buffer<float>(size_t(room) * 2 * kv_heads * d);
            V = buffer<float>(size_t(room) * 2 * kv_heads * d);
            Q = buffer<half>(size_t(room) * heads * d);
            G = buffer<half>(size_t(room) * heads * d);
            cs = buffer<float>(size_t(room) * rot);
            sn = buffer<float>(size_t(room) * rot);
            turn_cs.resize(size_t(room) * rot);
            turn_sn.resize(size_t(room) * rot);
            for (int t = 0; t < room; ++t) {
                float angle = t;
                const float step = std::pow(base, -1.f / rot);
                for (int i = 0; i < rot; ++i, angle *= step) { turn_cs[size_t(t) * rot + i] = std::cos(angle); turn_sn[size_t(t) * rot + i] = std::sin(angle); }
            }
        }
        // En una imagen cada token gira según su orden, su fila y su columna, repartidos entre los
        // ángulos de tres en tres. En el texto las tres posiciones son la misma.
        auto place = [&](int t, int order, int y, int x) {
            const int at[] = {order, y, x};
            for (int i = 0; i < rot; ++i) {
                const size_t from = size_t(at[i % 3]) * rot + i;
                cs[size_t(t) * rot + i] = turn_cs[from];
                sn[size_t(t) * rot + i] = turn_sn[from];
            }
        };
        std::vector<const float *> given(T);
        int at = 0, position = 0;
        auto text = [&](int end) { for (; at < end; ++at, ++position) place(at, position, position, position); };
        for (auto &p : pictures) {
            require(p.at >= at && p.w > 0 && p.h > 0 && p.at + p.w * p.h <= T, "imagen fuera del texto");
            text(p.at);
            for (int i = 0; i < p.w * p.h; ++i, ++at) { place(at, position, position + i / p.w, position + i % p.w); given[at] = p.rows + size_t(i) * D; }
            position += std::max(p.w, p.h);
        }
        text(T);
        for (int t = 0; t < T; ++t) if (!given[t]) file.soon(embd_offset + uint64_t(tokens[t]) * row, row);
        for (int t = 0; t < T; ++t) {
            float *to = h.get() + size_t(t) * D;
            if (given[t]) std::memcpy(to, given[t], size_t(D) * 4);
            else embed(tokens[t], to);
        }
        cut(T);
        std::fill(mixed.begin(), mixed.end(), 0);
        open_tiles = int(tiles.size());
        run(Enter);
        return logits.data();
    }
};
} // namespace edge::qwen35
