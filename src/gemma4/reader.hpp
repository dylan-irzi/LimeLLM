// Lectura de textos con NPU y CPU a la vez, para las capas de Gemma 4 que tienen KV propia.
//
// El texto se corta en teselas de 64 u 80 tokens que recorren las capas unas detrás de otras (ver
// ../qwen35/runner.hpp): mientras la NPU multiplica las matrices de una, la CPU hace la atención, las
// normas y las puertas de las demás. En cada capa una tesela solo espera a que las anteriores hayan
// escrito su KV. Las capas restantes y el último token los hace text.hpp.
//
// Todo va en INT8 con una escala por fila: matrices, activaciones y KV (memory.hpp). La KV que se
// escribe aquí es la misma que después lee la CPU al generar, sin copias ni conversiones. Los pesos y las
// activaciones se giran antes (turn, de TurboQuant): sin valores extremos, una pasada INT8 es tan precisa
// como dos sin girar, valor y resto, y la NPU trabaja la mitad.
#pragma once
#include "text.hpp"
#include "npu_attention.hpp"

namespace edge::gemma4 {
class Reader final : public Front, qwen35::Runner {
    using Unit = qwen35::Unit;
    using Slot = qwen35::Slot;
    // Add, Gate y Sum leen un producto por columnas. Split va por cabezas y el resto por filas.
    enum Stage { Embed, Place, Split, Attend, Ask, Soften, Join, Leave, Add, Post, Gate, Down, Sum, End };

    struct Matrices { Unit *qkv{}, *out{}, *ffn{}, *down{}; };
    const Text &text;
    const Layers &stack;
    const int D, P, heads, own;
    const uint64_t budget;
    int F = 0;
    Unit *ple{};
    std::vector<Matrices> matrices;
    OldAttention old;                               // atención global sobre los bloques ya completos
    std::vector<int> global;                        // por capa: su número entre las globales, o -1
    int globals = 0;

    // ---- Texto en curso ----
    const Input *in{};
    int64_t p0 = 0;
    std::vector<float> h, extra, q_scale;           // estados, PLE [token][capa][P] y escalas de Q
    std::vector<int8_t> Q;                          // [token][cabeza][dim]
    std::vector<std::vector<char>> split;           // por capa: teselas que ya han escrito su KV
    std::vector<int> ready_to;                      // por capa: cuántas seguidas desde la primera
    std::vector<Tile *> parked;
    int open_tiles = 0;

    // Bloques completos que ve el último token de la tesela en su capa.
    int blocks(const Tile &t) const { return global[t.layer] < 0 ? 0 : int((p0 + t.base + t.rows - 1) / kOld); }

    // ---- Orden de las etapas ----
    int pieces(const Tile &t) const override {
        switch (t.stage) {
        case Add: case Sum: return D / kWide;
        case Gate: return F / kWide;
        case Split: return heads + 2;
        default: return (t.rows + kStep - 1) / kStep;
        }
    }
    int urgency(const Tile &t) const override {
        switch (t.stage) {
        case Split: return 3;
        case Attend: return 2;
        case Add: case Gate: case Sum: return 1;
        default: return 0;
        }
    }
    const char *name(int stage) const override {
        static const char *names[] = {"embedding", "PLE", "reparto qkv", "atención", "consultas", "pesos", "unión", "salida", "suma atención", "entrada FFN", "puerta FFN", "salida FFN", "suma FFN", "fin de capa"};
        return names[stage];
    }
    bool hold(Tile &t) override {
        if (t.stage != Attend || ready_to[t.layer] >= t.index) return false;
        parked.push_back(&t);
        return true;
    }
    void advance(Tile &t) override {
        const Matrices &m = matrices[t.layer];
        switch (t.stage) {
        case Embed: multiply_then(t, *ple, Place); break;
        case Place: multiply_then(t, *m.qkv, Split); break;
        case Split: {
            auto &done = split[t.layer];
            int &n = ready_to[t.layer];
            done[t.index] = 1;
            while (n < int(done.size()) && done[n]) ++n;
            for (size_t i = 0; i < parked.size();) {
                Tile *w = parked[i];
                if (w->layer != t.layer || n < w->index) { ++i; continue; }
                parked.erase(parked.begin() + i);
                start(*w, Attend);
            }
            start(t, Attend);
            break;
        }
        case Attend:
            if (const int n = blocks(t)) { old.begin(*t.slot, global[t.layer], n, t.rows); start(t, Ask); }
            else start(t, Leave);
            break;
        case Ask: multiply_then(t, old, Soften); break;
        case Soften: old.weights_ready(*t.slot); multiply_then(t, old, Join); break;
        case Join:
            if (old.next(*t.slot)) multiply_then(t, old, Soften);
            else start(t, Leave);
            break;
        case Leave: multiply_then(t, *m.out, Add); break;
        case Add: start(t, Post); break;
        case Post: multiply_then(t, *m.ffn, Gate); break;
        case Gate: start(t, Down); break;
        case Down: multiply_then(t, *m.down, Sum); break;
        case Sum: start(t, End); break;
        case End:
            if (++t.layer < own) { multiply_then(t, *matrices[t.layer].qkv, Split); break; }
            give_back(t);
            if (--open_tiles == 0) finish();
            break;
        }
    }

    // ---- Etapas ----
    void stage(Tile &t, int i, float *x, std::vector<float> &) override {
        using namespace qwen35;
        Slot &s = *t.slot;
        const Matrices &m = matrices[t.layer];
        const Layer &y = stack.list[t.layer];
        const int m0 = i * kStep, m1 = std::min(m0 + kStep, t.rows), n = m1 - m0;
        const auto wide = [&](int r, int width) { return s.wide.get() + size_t(r) * width; };
        const auto state = [&](int r) { return &h[size_t(t.base + r) * D]; };
        // Pasa a INT8 las filas del trozo. Modifica from.
        const auto quantize = [&](const Unit &u, float *from) {
            for (int r = m0; r < m1; r += 4) s.quantize(u, from + size_t(r - m0) * u.shape->K, r, std::min(4, m1 - r));
        };
        const auto enter = [&](int layer) {
            for (int r = m0; r < m1; ++r) rms_norm(state(r), stack.list[layer].attn_norm, x + size_t(r - m0) * D, D, stack.eps);
            quantize(*matrices[layer].qkv, x);
        };
        // Una salida de ancho D espera en s.wide: su norma necesita la fila entera.
        const auto collect = [&](Unit &u) {
            for (int c = i * kWide; c < (i + 1) * kWide; c += 128) for (int r = 0; r < t.rows; ++r) s.read(u, r, c, 128, wide(r, D) + c);
        };
        const auto add_up = [&](const float *norm) {
            for (int r = m0; r < m1; ++r) { rms_norm(wide(r, D), norm, x, D, stack.eps); add(state(r), x, D); }
        };
        switch (t.stage) {
        case Embed:
            for (int r = m0; r < m1; ++r) {
                text.start_of(in[t.base + r], state(r));
                std::memcpy(x + size_t(r - m0) * D, state(r), size_t(D) * 4);
            }
            quantize(*ple, x);
            break;
        case Place:
            for (int c = 0; c < own * P; c += 128) for (int r = m0; r < m1; ++r) s.read(*ple, r, c, 128, x + size_t(r - m0) * own * P + c);
            for (int r = m0; r < m1; ++r) text.combine(in[t.base + r], x + size_t(r - m0) * own * P, &extra[size_t(t.base + r) * own * P], own);
            enter(0);
            break;
        case Split: {
            const int d = y.dim, at = std::min(i, heads) * d + (i > heads ? d : 0);
            s.read_rows(*m.qkv, t.rows, at, d, x, d);
            for (int r = 0; r < t.rows; ++r) {
                float *v = x + size_t(r) * d;
                const int64_t p = p0 + t.base + r;
                rms_norm(v, i < heads ? y.q_norm : i == heads ? y.k_norm : nullptr, v, d, stack.eps);
                if (i > heads) { y.write->set_value(p, v); continue; }
                rotate(v, stack.cosines(y.local, t.base + r), stack.sines(y.local, t.base + r), d / 2);
                if (i == heads) { y.write->set_key(p, v); continue; }
                const size_t row = size_t(t.base + r) * heads + i;
                q_scale[row] = y.write->ask(v, &Q[size_t(t.base) * heads * kMostDim + (size_t(r) * heads + i) * d]);
            }
            break;
        }
        case Attend: {
            const bool more = blocks(t);
            const Asked asked{*y.read, &Q[size_t(t.base) * heads * kMostDim], &q_scale[size_t(t.base) * heads], heads, p0 + t.base, 1, global[t.layer] < 0 ? 0 : kOld};
            Attention::rows(asked, m0 * heads, m1 * heads, wide(m0, heads * y.dim), size_t(y.dim), more ? old.top(s) + m0 * heads : nullptr, more ? old.sum(s) + m0 * heads : nullptr);
            break;
        }
        case Ask: old.ask(s, *y.read, &Q[size_t(t.base) * heads * kMostDim], &q_scale[size_t(t.base) * heads], m0 * heads, m1 * heads, i); break;
        case Soften: old.soften(s, p0 + t.base, m0 * heads, m1 * heads); break;
        case Join:
            old.join(s, m0 * heads, m1 * heads, s.wide.get());
            if (old.last(s)) Attention::finish(*y.read, n * heads, old.sum(s) + m0 * heads, wide(m0, heads * y.dim), size_t(y.dim));
            break;
        case Leave: quantize(*m.out, wide(m0, heads * y.dim)); break;
        case Add: collect(*m.out); break;
        case Post:
            add_up(y.post_attn);
            for (int r = m0; r < m1; ++r) rms_norm(state(r), y.ffn_norm, x + size_t(r - m0) * D, D, stack.eps);
            quantize(*m.ffn, x);
            break;
        case Gate:
            for (int c = i * kWide; c < (i + 1) * kWide; c += 128) for (int r = 0; r < t.rows; ++r) {
                float up[128], *g = wide(r, F) + c;
                s.read(*m.ffn, r, c, 128, g);
                s.read(*m.ffn, r, F + c, 128, up);
                gelu(g, 128);
                for (int j = 0; j < 128; ++j) g[j] *= up[j];
            }
            break;
        case Down: quantize(*m.down, wide(m0, F)); break;
        case Sum: collect(*m.down); break;
        case End: {
            thread_local Q8Rows q;
            add_up(y.post_ffn);
            q.resize(n, D);
            for (int r = 0; r < n; ++r) q.set(r, state(m0 + r));
            mul_panels(y.ple_gate, q, n, x, 0, P / 4);
            q.resize(n, P);
            for (int r = 0; r < n; ++r) {
                float *g = x + size_t(r) * P;
                const float *e = &extra[(size_t(t.base + m0 + r) * own + t.layer) * P];
                gelu(g, P);
                for (int j = 0; j < P; ++j) g[j] *= e[j];
                q.set(r, g);
            }
            mul_panels(y.ple_out, q, n, x, 0, D / 4);
            for (int r = 0; r < n; ++r) {
                float *v = x + size_t(r) * D, *to = state(m0 + r);
                rms_norm(v, y.ple_norm, v, D, stack.eps);
                add(to, v, D);
                for (int j = 0; j < D; ++j) to[j] *= y.scale;
            }
            if (t.layer + 1 < own) enter(t.layer + 1);
            break;
        }
        }
    }

    static constexpr int kMostDim = 512;

public:
    qwen35::Stats stats() const { auto s = Runner::stats(); s.npu_bytes += old.device_bytes(); return s; }

    // budget: bytes de memoria de la NPU. Las matrices que no quepan se calculan en la CPU.
    Reader(const std::string &path, const Text &text, int threads, uint64_t budget)
        : Runner(path, "gemma4.", threads, 0), text(text), stack(text.stack()), D(int(stack.E)), P(int(stack.P)), heads(stack.heads), own(text.own_layers()), budget(budget) {
        ple = unit("ple", D, {{"per_layer_model_proj.weight", P * int(stack.list.size())}}, own * P);
        for (int l = 0; l < own; ++l) {
            const Layer &y = stack.list[l];
            const auto b = "blk." + std::to_string(l) + ".";
            qwen35::require(l == 0 || y.ff == F, "capas de distinto ancho");
            F = y.ff;
            Matrices m;
            m.qkv = unit("qkv", D, {{b + "attn_q.weight", heads * y.dim}, {b + "attn_k.weight", y.dim}, {b + "attn_v.weight", y.dim}});
            m.out = unit("attn_out", heads * y.dim, {{b + "attn_output.weight", D}});
            m.ffn = unit("ffn", D, {{b + "ffn_gate.weight", F}, {b + "ffn_up.weight", F}});
            m.down = unit("down", F, {{b + "ffn_down.weight", D}});
            matrices.push_back(m);
        }
        qwen35::require(D % kWide == 0 && F % kWide == 0 && own * P % 128 == 0, "dimensiones no admitidas");
        for (auto &u : units) { qwen35::require(qwen35::can_turn(u->shape->K), "dimensiones no admitidas"); u->turned = true; }
        for (int l = 0; l < own; ++l) global.push_back(stack.list[l].local ? -1 : globals++);
        for (int l = 0; l < own; ++l) qwen35::require(global[l] < 0 || (stack.list[l].dim == kWide512 && heads == 8), "atención no admitida");
        prepare(budget, std::max(size_t(kStep) * (std::max(F, own * P) + D), size_t(qwen35::kRows) * kMostDim));
    }
    ~Reader() override { stop(); }

    void read(const Input *from, int M, int64_t at, int out, float *last) override {
        in = from;
        p0 = at;
        h.resize(size_t(M) * D);
        extra.resize(size_t(M) * own * P);
        Q.resize(size_t(M) * heads * kMostDim);
        q_scale.resize(size_t(M) * heads);
        cut(M);
        old.prepare(int(slots.size()), globals, int((at + M - 1) / kOld), int((text.context() + kCell) / kOld), has_npu(),
                    budget - std::min(budget, Runner::stats().npu_bytes));
        split.assign(own, std::vector<char>(tiles.size(), 0));
        ready_to.assign(own, 0);
        open_tiles = int(tiles.size());
        run(Embed);
        std::memcpy(last, &h[size_t(M - out) * D], size_t(out) * D * 4);
    }
};
} // namespace edge::gemma4
