// Backend RKNN INT8 para el prefill de Gemma 4 E2B. Sustituye a src/rknn.cpp en
// el ejecutable experimental y conserva la interfaz de src/accelerator.hpp.
//
// Las matrices con la misma entrada forman una unidad y comparten conversión y
// envío: {gate, up}, {down}, {q, k, v}, {salida de atención} y la proyección PLE.
// El primer nodo del grafo que pertenece a la unidad ejecuta todo. Los demás solo
// convierten su parte de C. llama.cpp queda sin modificar (ld --wrap).
//
// Variables de diagnóstico:
//   EDGE_NPU_PROFILE=1  tiempo por tipo de nodo y por fase, en stderr
//   EDGE_NPU_CHECK=1    compara cada nodo con la CPU real (lento)
//   EDGE_NPU_UNITS=...  subconjunto de ff,down,attn,out,ple
//   EDGE_NPU_DUAL=...   unidades con activación en dos pasadas INT8 (defecto: todas menos ple)
//   EDGE_NPU_KSPLIT=K   K mínimo para repartir por K en lugar de N
//   EDGE_NPU_AC=norm   A y C en diseño normal en lugar de nativo
//   EDGE_ATTN=0         desactiva la atención Q8_0 por bloques
//   EDGE_NPU_ATTN=N     atención en NPU desde N claves (0: nunca; defecto: lo decide Rust)
//   EDGE_NPU_ATTN_MIB   límite de la copia INT8 de la KV (defecto 256)
//   EDGE_BF16=0         desactiva los kernels CPU propios (BF16 y tanh)
#include "accelerator.hpp"
#include "../disk/stream.hpp"
#include "draft_head.hpp"
#include "fast_head.hpp"
#include "npu_attention.hpp"
#include "ggml-backend.h"
#include "ggml-cpu-impl.h"
#include "gguf.h"
#include "rknn_matmul_api.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <unordered_map>
#include <vector>

using namespace edge::npu;

struct PlanUnit { uint32_t k, n; uint64_t bytes; uint32_t selected, reserved; };
struct PlanCosts { double cpu_gmacs, npu_gmacs, a_ns, c_ns, submit_us; };
extern "C" {
uint64_t edge_npu_plan(PlanUnit *, size_t, uint32_t m, uint64_t budget, const PlanCosts *);
bool edge_npu_split(uint32_t len, uint32_t align, uint32_t parts, uint32_t *out);
int edge_npu_rows(int m, int min, int block);
bool edge_npu_attention(int tokens, int64_t keys, int dim);
bool __real_ggml_cpu_extra_compute_forward(ggml_compute_params *, ggml_tensor *);
}

namespace {
using Clock = std::chrono::steady_clock;
constexpr int kCores = 3;
constexpr int kLayers = 15;     // Productoras de KV. El resto se poda en prefill.
constexpr int kMinRows = 32;

uint64_t since(Clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t).count();
}
void require(bool ok, const std::string &what) { if (!ok) throw std::runtime_error(what); }
bool flag(const char *name, bool fallback) {
    const char *v = std::getenv(name);
    return v ? *v == '1' : fallback;
}

struct Unit;
Layout layout(int M, int cell, int cols);
struct Weight {
    std::string name;
    ggml_type type;
    uint64_t offset;
    int k, n, base;             // base: primera columna dentro de la unidad
    Unit *unit;
};

// Contextos de una forma (K,N) para un número fijo de filas.
struct Group {
    int rows = 0;
    struct Core {
        rknn_matmul_ctx ctx{};
        rknn_matmul_io_attr io{};
        rknn_tensor_mem *a{}, *c{};
        std::unordered_map<const Unit *, rknn_tensor_mem *> imported;
        const Unit *bound{};
        bool made = false, owns_a = false;
    } core[kCores];
    std::vector<float> sa;
    ~Group() {
        for (auto &c : core) {
            for (auto &i : c.imported) if (i.second) rknn_destroy_mem(c.ctx, i.second);
            if (c.a) rknn_destroy_mem(c.ctx, c.a);
            if (c.c) rknn_destroy_mem(c.ctx, c.c);
        }
        for (auto &c : core) if (c.made) rknn_matmul_destroy(c.ctx);
    }
};
struct Shape {
    int k, n;
    bool dual;                  // el contexto tiene 2 x filas: valor y residuo
    bool by_k;                  // Un tramo de K por núcleo y suma en CPU
    uint32_t cut[kCores + 1];
    std::map<int, std::unique_ptr<Group>> groups;
};

struct Unit {
    std::string label;
    int k = 0, n = 0;
    bool dual = false;
    std::vector<Weight *> parts;
    Shape *shape{};
    rknn_tensor_mem *b[kCores]{};
    rknn_matmul_ctx owner[kCores]{};
    std::vector<float> sb;
    bool ready = false, verified = false;
    // Resultado aún no consumido por los demás nodos de la unidad.
    uint32_t pending = 0;
    const void *input{};
    Group *result{};
};

std::atomic<uint64_t> alloc_us{0}, read_us{0}, pack_us{0};   // suma entre hilos salvo alloc
struct Phase { uint64_t quant = 0, run = 0, dequant = 0, sends = 0; };

struct State {
    int fd = -1, block = 0;
    bool check, native = true, enabled = true, enabled_attention = true;
    std::unordered_map<std::string, std::unique_ptr<Weight>> weights;
    std::vector<std::unique_ptr<Unit>> units;
    std::map<std::tuple<int, int, bool>, std::unique_ptr<Shape>> shapes;
    std::map<std::string, Phase> phases;
    std::map<std::string, std::pair<double, double>> errors; // delta², norma²
    std::vector<float> reference;
    NpuStats stats{};
    std::unique_ptr<NpuAttention> attention;
    int64_t attention_from = -1;    // -1: decide Rust
    std::map<int, NpuAttention::Times> attention_times;     // tras release()
    std::thread freeing;
    // Devuelve toda la memoria de la NPU. Las estadísticas se conservan y todo sigue en CPU.
    // El driver tarda unos 330 ms: se hace en otro hilo y fuera de los núcleos que generan.
    // Con enabled a false y attention vacío, el grafo ya no toca nada de lo que se libera.
    void release() {
        if (freeing.joinable()) return;
        enabled = false;
        std::shared_ptr<NpuAttention> old = std::move(attention);
        if (old) {
            stats.bytes += old->memory();
            attention_times = std::move(old->times);
        }
        freeing = std::thread([this, old = std::move(old)]() mutable {
            cpu_set_t mine, rest;
            CPU_ZERO(&rest);
            if (!sched_getaffinity(0, sizeof mine, &mine)) {
                for (int i = 0; i < int(sysconf(_SC_NPROCESSORS_CONF)); ++i) if (!CPU_ISSET(i, &mine)) CPU_SET(i, &rest);
                if (CPU_COUNT(&rest)) sched_setaffinity(0, sizeof rest, &rest);
            }
            old.reset();
            free_memory();
        });
    }
    void free_memory() {
        for (auto &u : units) {
            for (int i = 0; i < kCores; ++i) if (u->b[i]) {
                rknn_destroy_mem(u->owner[i], u->b[i]);
                u->b[i] = nullptr;
            }
            u->ready = false;
            u->pending = 0;
            u->shape = nullptr;
            u->result = nullptr;
        }
        shapes.clear();
    }
    ~State() {
        if (freeing.joinable()) freeing.join();
        attention.reset();
        free_memory();
        if (fd >= 0) close(fd);
    }
};
State *state = nullptr;
Layout layout(int M, int cell, int cols) {
    return state->native ? Layout{size_t(M), size_t(cell)} : Layout{1, size_t(cols)};
}

// Perfil por nodo. Lo lleva solo el trabajador 0. Atribuye a cada nodo el tiempo
// hasta que empieza el siguiente, barrera incluida.
struct Profile {
    std::map<std::string, std::pair<uint64_t, double>> time[2];
    std::string last;
    int kind = 0;
    Clock::time_point at;
    void mark(const ggml_tensor *op) {
        const auto now = Clock::now();
        if (!last.empty()) {
            auto &t = time[kind][last];
            ++t.first;
            t.second += std::chrono::duration<double, std::milli>(now - at).count();
        }
        last = ggml_op_desc(op);
        if (op->op == GGML_OP_MUL_MAT) {
            std::string n = op->src[0]->name;
            if (n.rfind("blk.", 0) == 0) {
                const int layer = std::atoi(n.c_str() + 4);
                n = n.substr(n.find('.', 4) + 1) + (layer < kLayers ? "" : " (15-34)");
            }
            last += " " + n;
        }
        // Los nodos con más de una fila pertenecen al prefill. Con una sola fila
        // se conserva la fase del grafo en curso.
        if (op->op == GGML_OP_GET_ROWS && std::string(op->src[0]->name) == "per_layer_token_embd.weight")
            kind = op->ne[1] > 1 ? 0 : 1;
        at = now;
    }
    void dump() {
        for (int p = 0; p < 2; ++p) {
            std::fprintf(stderr, "EDGEPROFILE {\"phase\":\"%s\",\"ms\":{", p ? "decode" : "prefill");
            const char *sep = "";
            for (auto &i : time[p]) {
                std::fprintf(stderr, "%s\"%s\":[%llu,%.3f]", sep, i.first.c_str(),
                             (unsigned long long)i.second.first, i.second.second);
                sep = ",";
            }
            std::fprintf(stderr, "}}\n");
        }
    }
} profile;
bool profiling = false, fast_bf16 = true;
bool fast_attn;


template <class F> void parallel(int count, F f) {
    std::atomic<int> next{0};
    std::vector<std::thread> t;
    auto body = [&] { for (int i; (i = next++) < count;) f(i); };
    for (int i = 1; i < 4; ++i) t.emplace_back(body);
    body();
    for (auto &x : t) x.join();
}

Group *group(Shape &s, int rows) {
    auto &slot = s.groups[rows];
    if (slot) return slot.get();
    auto g = std::make_unique<Group>();
    g->rows = rows;             // filas lógicas
    const int M = s.dual ? 2 * rows : rows;
    g->sa.resize(rows);
    for (int i = 0; i < kCores; ++i) {
        auto &c = g->core[i];
        const int part = s.cut[i + 1] - s.cut[i];
        rknn_matmul_info info{};
        info.M = M;
        info.K = s.by_k ? part : s.k;
        info.N = s.by_k ? s.n : part;
        info.type = RKNN_INT8_MM_INT8_TO_INT32;
        info.B_layout = RKNN_MM_LAYOUT_NATIVE;
        info.AC_layout = state->native ? RKNN_MM_LAYOUT_NATIVE : RKNN_MM_LAYOUT_NORM;
        require(!rknn_matmul_create(&c.ctx, &info, &c.io), "rknn_matmul_create");
        c.made = true;
        require(!rknn_matmul_set_core_mask(c.ctx, rknn_core_mask(1 << i)), "máscara de núcleo");
        const auto &A = c.io.A, &B = c.io.B, &C = c.io.C;
        require((state->native ? A.n_dims == 3 && int(A.dims[0]) == info.K / kA && int(A.dims[1]) == M && A.dims[2] == kA &&
                    C.n_dims == 3 && int(C.dims[0]) == info.N / kC && int(C.dims[1]) == M && C.dims[2] == kC
                    : A.n_dims == 2 && C.n_dims == 2) && int(A.size) == M * info.K && int(C.size) == M * info.N * 4 &&
                B.n_dims == 4 && int(B.dims[0]) == info.N / kB && int(B.dims[1]) == info.K / kB &&
                B.dims[2] == kB && B.dims[3] == kB,
                "diseño nativo inesperado");
        c.owns_a = s.by_k || i == 0;
        c.a = c.owns_a ? rknn_create_mem2(c.ctx, A.size, RKNN_FLAG_MEMORY_CACHEABLE)
                       : rknn_create_mem_from_fd(c.ctx, g->core[0].a->fd, g->core[0].a->virt_addr, A.size, 0);
        c.c = rknn_create_mem2(c.ctx, C.size, RKNN_FLAG_MEMORY_CACHEABLE);
        require(c.a && c.c && c.a->virt_addr && c.c->virt_addr, "reserva A/C");
        require(!rknn_matmul_set_io_mem(c.ctx, c.a, &c.io.A) &&
                !rknn_matmul_set_io_mem(c.ctx, c.c, &c.io.C), "enlace A/C");
        state->stats.bytes += (c.owns_a ? A.size : 0) + uint64_t(C.size);
    }
    slot = std::move(g);
    return slot.get();
}

void load(Unit &u) {
    Group *g = group(*u.shape, state->block);
    const Shape &s = *u.shape;
    u.sb.resize(u.n);
    const auto t0 = Clock::now();
    for (int i = 0; i < kCores; ++i) {
        auto &c = g->core[i];
        u.b[i] = rknn_create_mem2(c.ctx, c.io.B.size, RKNN_FLAG_MEMORY_CACHEABLE);
        u.owner[i] = c.ctx;
        require(u.b[i] && u.b[i]->virt_addr, "reserva B");
        state->stats.bytes += c.io.B.size;
    }
    alloc_us += since(t0);
    for (const Weight *w : u.parts) {
        const size_t row = ggml_row_size(w->type, w->k), chunk = 128;
        std::atomic<bool> ok{true};
        parallel((w->n + chunk - 1) / chunk, [&](int job) {
            const int n0 = job * int(chunk), count = std::min<int>(chunk, w->n - n0);
            const auto t1 = Clock::now();
            std::vector<uint8_t> raw(row * count);
            for (size_t done = 0; done < raw.size();) {
                const auto got = pread(state->fd, raw.data() + done, raw.size() - done, w->offset + n0 * row + done);
                if (got <= 0) { ok = false; return; }
                done += got;
            }
            read_us += since(t1);
            const auto t2 = Clock::now();
            std::vector<float> f;
            if (w->type == GGML_TYPE_BF16) {
                f.resize(size_t(count) * w->k);
                for (size_t i = 0; i < f.size(); ++i) f[i] = bf16(reinterpret_cast<uint16_t *>(raw.data())[i]);
            }
            for (int n = 0; n < count; n += kB) {
                const int col = w->base + n0 + n;
                for (int j = 0; j < kB; ++j) {
                    const float top = f.empty() ? 0 : peak(&f[size_t(n + j) * w->k], w->k);
                    u.sb[col + j] = f.empty() ? q4_row_scale(&raw[(n + j) * row], w->k) : top > 0 ? top / 127.f : 1.f;
                }
                for (int i = 0; i < kCores; ++i) {
                    if (!s.by_k && (col < int(s.cut[i]) || col >= int(s.cut[i + 1]))) continue;
                    const int k0 = s.by_k ? s.cut[i] : 0, kn = s.by_k ? s.cut[i + 1] - s.cut[i] : w->k;
                    auto *dst = static_cast<int8_t *>(u.b[i]->virt_addr) + size_t(col - (s.by_k ? 0 : s.cut[i])) * kn;
                    if (f.empty()) pack_q4_group(&raw[n * row], row, k0, kn, &u.sb[col], dst);
                    else pack_f32_group(&f[size_t(n) * w->k], w->k, k0, kn, &u.sb[col], dst);
                }
            }
            pack_us += since(t2);
        });
        require(ok, "lectura de " + w->name);
    }
    for (int i = 0; i < kCores; ++i)
        require(!rknn_mem_sync(u.owner[i], u.b[i], RKNN_MEMORY_SYNC_TO_DEVICE), "sincronización B");
    u.ready = true;
}

bool bind(Unit &u, Group &g, int i) {
    auto &c = g.core[i];
    if (c.bound == &u) return true;
    auto *mem = u.b[i];
    if (c.ctx != u.owner[i]) {
        auto &slot = c.imported[&u];
        if (!slot) slot = rknn_create_mem_from_fd(c.ctx, mem->fd, mem->virt_addr, c.io.B.size, 0);
        mem = slot;
    }
    if (!mem || rknn_matmul_set_io_mem(c.ctx, mem, &c.io.B)) return false;
    c.bound = &u;
    return true;
}

// La salida INT32 es exacta. Recalcular unas celdas detecta fallos del driver,
// de coherencia de caché o de diseño sin pagar una referencia completa.
bool exact(const Unit &u, const Group &g, int m) {
    std::mt19937 rng(u.k * 31 + u.n);
    const Shape &s = *u.shape;
    const int M = s.dual ? 2 * g.rows : g.rows;
    for (int t = 0; t < 12; ++t) {
        const int i = t % kCores, row = int(rng() % m) + (s.dual && (t / kCores) % 2 ? g.rows : 0);
        const int kn = s.by_k ? s.cut[i + 1] - s.cut[i] : u.k, nn = s.by_k ? u.n : s.cut[i + 1] - s.cut[i];
        const int n = rng() % nn;
        const auto *a = static_cast<const int8_t *>(g.core[i].a->virt_addr);
        const auto *b = static_cast<const int8_t *>(u.b[i]->virt_addr) + size_t(n / kB) * kB * kn + n % kB * kB;
        const auto la = layout(M, kA, kn), lc = layout(M, kC, nn);
        int32_t sum = 0;
        for (int k = 0; k < kn; ++k)
            sum += int(a[k / kA * kA * la.col + row * la.row + k % kA]) * b[size_t(k / kB) * kB * kB + k % kB];
        if (sum != static_cast<const int32_t *>(g.core[i].c->virt_addr)[n / kC * kC * lc.col + row * lc.row + n % kC])
            return false;
    }
    return true;
}

void slice(int m, int ith, int nth, int &from, int &to) {
    const int cells = (m + 3) / 4;
    from = std::min(m, cells * ith / nth * 4);
    to = std::min(m, cells * (ith + 1) / nth * 4);
}

Weight *find(const ggml_tensor *op) {
    if (!state || !state->enabled || op->op != GGML_OP_MUL_MAT || op->type != GGML_TYPE_F32 || op->ne[1] < kMinRows) return nullptr;
    const auto it = state->weights.find(op->src[0]->name);
    if (it == state->weights.end()) return nullptr;
    auto *w = it->second.get();
    const auto *x = op->src[1];
    if (!w->unit->ready || op->src[0]->type != w->type || op->src[0]->ne[0] != w->k || op->src[0]->ne[1] != w->n ||
        x->type != GGML_TYPE_F32 || x->ne[0] != w->k || op->ne[0] != w->n || x->ne[1] != op->ne[1] ||
        !ggml_is_matrix(op) || !ggml_is_matrix(x) || !ggml_is_contiguous(op) || !ggml_is_contiguous(x) ||
        op->ne[1] > state->block) return nullptr;
    return w;
}

bool compute_bf16(ggml_compute_params *p, ggml_tensor *op) {
    const auto *w = op->src[0], *x = op->src[1];
    if (!fast_bf16 || op->op != GGML_OP_MUL_MAT || w->type != GGML_TYPE_BF16 || x->type != GGML_TYPE_F32 ||
        op->type != GGML_TYPE_F32 || !ggml_is_matrix(w) || !ggml_is_matrix(x) || w->ne[0] % 8 || w->ne[1] % 4 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(op)) return false;
    const int cells = w->ne[1] / 4;
    mul_bf16(static_cast<const uint16_t *>(w->data), w->ne[0], cells * p->ith / p->nth * 4,
             cells * (p->ith + 1) / p->nth * 4, static_cast<const float *>(x->data), x->ne[1],
             static_cast<float *>(op->data), op->ne[0]);
    return true;
}

bool compute_tanh(ggml_compute_params *p, ggml_tensor *op) {
    if (!fast_bf16 || op->op != GGML_OP_UNARY || ggml_get_unary_op(op) != GGML_UNARY_OP_TANH || op->type != GGML_TYPE_F32 ||
        op->src[0]->type != GGML_TYPE_F32 || !ggml_is_contiguous(op) || !ggml_is_contiguous(op->src[0])) return false;
    const size_t cells = (ggml_nelements(op) + 15) / 16, n = ggml_nelements(op);
    const size_t from = std::min(n, cells * p->ith / p->nth * 16), to = std::min(n, cells * (p->ith + 1) / p->nth * 16);
    tanh_f32(static_cast<const float *>(op->src[0]->data) + from, static_cast<float *>(op->data) + from, to - from);
    return true;
}

// Q F32, KV Q8_0 con una sola cabeza compartida y máscara FP16: el caso de Gemma 4 E2B.
bool compute_attention(ggml_compute_params *p, ggml_tensor *op) {
    if (!fast_attn || op->op != GGML_OP_FLASH_ATTN_EXT) return false;
    const auto *q = op->src[0], *k = op->src[1], *v = op->src[2], *mask = op->src[3];
    for (int i = 4; i < GGML_MAX_SRC; ++i) if (op->src[i]) return false;
    float scale, bias, cap;
    std::memcpy(&scale, reinterpret_cast<float *>(op->op_params), 4);
    std::memcpy(&bias, reinterpret_cast<float *>(op->op_params) + 1, 4);
    std::memcpy(&cap, reinterpret_cast<float *>(op->op_params) + 2, 4);
    const int heads = q->ne[2], tokens = q->ne[1];
    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_Q8_0 || v->type != GGML_TYPE_Q8_0 || bias || cap ||
        q->ne[3] != 1 || k->ne[2] != 1 || k->ne[3] != 1 || v->ne[2] != 1 || v->ne[3] != 1 || k->ne[0] % 32 || v->ne[0] % 32 ||
        k->ne[0] != q->ne[0] || k->ne[1] != v->ne[1] || q->nb[0] != 4 || 
        (mask && (mask->type != GGML_TYPE_F16 || mask->ne[0] < k->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1))) return false;
    const int all = heads * tokens;
    const AttnJob base{nullptr, nullptr, nullptr, all, int(k->ne[0]), int(v->ne[0]), k->ne[1],
                       static_cast<const uint8_t *>(k->data), static_cast<const uint8_t *>(v->data), k->nb[1], v->nb[1], scale};
    auto rows = [&](int from, int to, std::vector<const float *> &qs, std::vector<const uint16_t *> &ms, std::vector<float *> &ys) {
        qs.clear(); ms.clear(); ys.clear();
        for (int r = from; r < to; ++r) {
            const int h = r / tokens, t = r % tokens;
            qs.push_back(reinterpret_cast<const float *>(static_cast<const char *>(q->data) + t * q->nb[1] + h * q->nb[2]));
            if (mask) ms.push_back(reinterpret_cast<const uint16_t *>(static_cast<const char *>(mask->data) + t * mask->nb[1]));
            ys.push_back(reinterpret_cast<float *>(static_cast<char *>(op->data) + (h + size_t(t) * op->ne[1]) * op->nb[1]));
        }
    };
    auto point = [&](AttnJob j, std::vector<const float *> &qs, std::vector<const uint16_t *> &ms, std::vector<float *> &ys) {
        j.q = qs.data(); j.mask = mask ? ms.data() : nullptr; j.out = ys.data(); j.nq = qs.size();
        return j;
    };
    static std::vector<const float *> sq;       // compartidos: los escribe el hilo 0 entre barreras
    static std::vector<const uint16_t *> sm;
    static std::vector<float *> sy;

    // Contexto largo en prefill: NPU.
    const auto *s = state;
    if (s && s->enabled && s->enabled_attention && s->attention && tokens >= kMinRows && p->nth <= 4 &&
        (s->attention_from < 0 ? edge_npu_attention(tokens, base.nkv, base.dk) : s->attention_from && base.nkv >= s->attention_from)) {
        static bool go;
        auto &a = *s->attention;
        ggml_barrier(p->threadpool);
        if (p->ith == 0) {
            rows(0, all, sq, sm, sy);
            try { go = a.prepare(point(base, sq, sm, sy)); }
            catch (const std::exception &e) { std::fprintf(stderr, "RKNN %s\n", e.what()); go = false; ++state->stats.failed; state->enabled_attention = false; }
        }
        ggml_barrier(p->threadpool);
        if (go) {
            a.refresh_part(p->ith, p->nth);
            ggml_barrier(p->threadpool);
            if (p->ith == 0) a.launch();
            ggml_barrier(p->threadpool);
            a.run(p->ith);
            const bool ok = a.finish(p->ith, p->nth);
            ggml_barrier(p->threadpool);
            if (ok) { if (p->ith == 0) ++state->stats.used; return true; }
            if (p->ith == 0) {
                ++state->stats.failed;
                state->enabled_attention = false;
                std::fprintf(stderr, "RKNN: fallo en la atención, sigue en CPU\n");
            }
            ggml_barrier(p->threadpool);
        }
    }

    // Pocas consultas y muchas claves (generación): repartir claves. Repartir
    // consultas obligaría a cada hilo a descuantizar toda la V.
    if (all <= 64 && base.nkv >= 512 && p->nth > 1) {
        struct Part { std::vector<float> top, sum, acc; };
        static std::vector<Part> parts;
        ggml_barrier(p->threadpool);
        if (p->ith == 0) { rows(0, all, sq, sm, sy); parts.resize(p->nth); }
        ggml_barrier(p->threadpool);
        Part &mine = parts[p->ith];
        mine.top.assign(all, 0); mine.sum.assign(all, 0); mine.acc.resize(size_t(all) * base.dv);
        thread_local std::vector<float *> ys;
        ys.clear();
        for (int r = 0; r < all; ++r) ys.push_back(&mine.acc[size_t(r) * base.dv]);
        auto j = point(base, sq, sm, ys);
        const int64_t cells = (base.nkv + 63) / 64;
        j.from = cells * p->ith / p->nth * 64;
        j.to = std::min(base.nkv, cells * (p->ith + 1) / p->nth * 64);
        j.top = mine.top.data(); j.sum = mine.sum.data();
        attention_q8(j);
        ggml_barrier(p->threadpool);
        for (int r = all * p->ith / p->nth; r < all * (p->ith + 1) / p->nth; ++r) {
            float top = -std::numeric_limits<float>::infinity(), sum = 0;
            std::fill(sy[r], sy[r] + base.dv, 0.f);
            for (auto &t : parts) attention_join(top, sum, sy[r], t.top[r], t.sum[r], &t.acc[size_t(r) * base.dv], base.dv);
            for (int c = 0; c < base.dv; ++c) sy[r][c] *= sum > 0 ? 1 / sum : 0;
        }
        return true;
    }

    const int r0 = int64_t(all) * p->ith / p->nth, r1 = int64_t(all) * (p->ith + 1) / p->nth;
    if (r0 == r1) return true;
    thread_local std::vector<const float *> qs;
    thread_local std::vector<const uint16_t *> ms;
    thread_local std::vector<float *> ys;
    rows(r0, r1, qs, ms, ys);
    attention_q8(point(base, qs, ms, ys));
    return true;
}

// Última matriz del borrador: solo los grupos de tokens más probables.
edge::DraftHead *draft_head = nullptr;
bool compute_draft_head(ggml_compute_params *p, ggml_tensor *op) {
    if (!draft_head || op->op != GGML_OP_MUL_MAT) return false;
    const auto *w = op->src[0], *x = op->src[1];
    auto &h = *draft_head;
    if (w->ne[0] != h.width || w->ne[1] != h.tokens || w->type != GGML_TYPE_Q8_0 || ggml_nrows(x) != 1 ||
        x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
    auto *out = static_cast<float *>(op->data);
    std::fill(out + int64_t(h.tokens) * p->ith / p->nth, out + int64_t(h.tokens) * (p->ith + 1) / p->nth,
              -std::numeric_limits<float>::infinity());
    if (p->ith == 0) h.choose(static_cast<const float *>(x->data));
    ggml_barrier(p->threadpool);
    h.score(static_cast<const uint8_t *>(w->data), w->nb[1], h.top * p->ith / p->nth, h.top * (p->ith + 1) / p->nth, out);
    return true;
}

// Matriz de salida del modelo grande: criba reducida y valor exacto de los candidatos.
edge::FastHead *fast_head = nullptr;
bool compute_fast_head(ggml_compute_params *p, ggml_tensor *op) {
    if (!fast_head || op->op != GGML_OP_MUL_MAT) return false;
    const auto *w = op->src[0], *x = op->src[1];
    auto &h = *fast_head;
    if (w->ne[0] != h.width() || w->ne[1] != h.tokens() || w->type != GGML_TYPE_Q8_0 || !ggml_is_matrix(w) ||
        std::strcmp(w->name, "token_embd.weight") || x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
        !ggml_is_matrix(x) || x->nb[0] != 4 || !ggml_is_contiguous(op)) return false;
    static bool checked = false, valid = false;     // los escribe el hilo 0 entre barreras
    const auto *weights = static_cast<const uint8_t *>(w->data);
    ggml_barrier(p->threadpool);
    if (p->ith == 0) {
        if (!checked) {
            valid = h.matches(weights, w->nb[1]);
            checked = true;
            if (!valid) std::fprintf(stderr, "limellm: la cabeza rápida es de otro modelo, se usa la matriz completa\n");
        }
    }
    ggml_barrier(p->threadpool);
    if (!valid) return false;
    auto *out = static_cast<float *>(op->data);
    const int64_t all = ggml_nelements(op);
    std::fill(out + all * p->ith / p->nth, out + all * (p->ith + 1) / p->nth, -std::numeric_limits<float>::infinity());
    static bool sure = false, stop = false;
    for (int r = 0; r < x->ne[1]; ++r) {
        auto *row = out + r * op->ne[0];
        if (p->ith == 0) h.begin(reinterpret_cast<const float *>(static_cast<const char *>(x->data) + r * x->nb[1]), p->nth);
        ggml_barrier(p->threadpool);
        h.turn(p->ith, p->nth);
        ggml_barrier(p->threadpool);
        if (p->ith == 0) h.tables();
        ggml_barrier(p->threadpool);
        h.scan(p->ith, p->nth);
        ggml_barrier(p->threadpool);
        if (p->ith == 0) sure = h.merge(weights, w->nb[1]);
        ggml_barrier(p->threadpool);
        if (!sure) return false;        // sin garantía: matriz completa
        h.refine(weights, w->nb[1], p->ith, p->nth, row);
        ggml_barrier(p->threadpool);
        if (p->ith == 0) stop = h.rejects(r, row);
        ggml_barrier(p->threadpool);
        if (stop) break;
    }
    return true;
}

// La copia INT8 de la KV debe saber qué filas cambian.
void track_kv(const ggml_tensor *op) {
    const auto *rows = op->src[1];
    if (!state || !state->attention || op->op != GGML_OP_SET_ROWS || !rows) return;
    if (rows->type == GGML_TYPE_I64) state->attention->written(op->data, static_cast<const int64_t *>(rows->data), ggml_nelements(rows));
    else if (rows->type == GGML_TYPE_I32) state->attention->written(op->data, static_cast<const int32_t *>(rows->data), ggml_nelements(rows));
    else state->attention->forget();
}

// Variables compartidas entre trabajadores. Las escribe el 0 entre barreras.
Group *active;
bool rerun, failed;
std::atomic<bool> core_failed;

bool listed(const char *, const std::string &, const char *);
bool compute(ggml_compute_params *p, ggml_tensor *op, Weight &w) {
    Unit &u = *w.unit;
    const auto *x = op->src[1];
    const int m = op->ne[1];
    const Shape &s = *u.shape;
    uint32_t bit = 0;
    for (size_t i = 0; i < u.parts.size(); ++i) if (u.parts[i] == &w) bit = 1u << i;
    ggml_barrier(p->threadpool);
    Clock::time_point t0 = Clock::now();
    if (p->ith == 0) {
        rerun = !(u.pending & bit) || u.input != x;
        failed = false;
        core_failed = false;
        if (rerun) {
            active = nullptr;
            try { active = group(*u.shape, edge_npu_rows(m, kMinRows, state->block)); }
            catch (const std::exception &e) { std::fprintf(stderr, "RKNN %s: %s\n", u.label.c_str(), e.what()); failed = true; }
        } else active = u.result;
    }
    ggml_barrier(p->threadpool);
    int m0, m1;
    slice(m, p->ith, p->nth, m0, m1);
    if (rerun && !failed) {
        Group &g = *active;
        const int fine = s.dual ? g.rows : 0, M = g.rows + fine;
        const auto *in = static_cast<const float *>(x->data);
        scale_a(in, u.k, m0, m1, u.k, g.sa.data());
        for (int i = 0; i < (s.by_k ? kCores : 1); ++i)
            quant_a(in + (s.by_k ? s.cut[i] : 0), u.k, m0, m1, layout(M, kA, s.by_k ? s.cut[i + 1] - s.cut[i] : u.k), s.by_k ? s.cut[i + 1] - s.cut[i] : u.k,
                    static_cast<int8_t *>(g.core[i].a->virt_addr), g.sa.data(), fine);
        ggml_barrier(p->threadpool);
        const auto t1 = Clock::now();
        if (p->ith == 0) for (int i = 0; i < (s.by_k ? kCores : 1); ++i)
            if (rknn_mem_sync(g.core[i].ctx, g.core[i].a, RKNN_MEMORY_SYNC_TO_DEVICE)) core_failed = true;
        ggml_barrier(p->threadpool);
        for (int i = 0; i < kCores; ++i) if (i % p->nth == p->ith) {
            auto &c = g.core[i];
            if (!bind(u, g, i) || rknn_matmul_run(c.ctx) || rknn_mem_sync(c.ctx, c.c, RKNN_MEMORY_SYNC_FROM_DEVICE))
                core_failed = true;
        }
        ggml_barrier(p->threadpool);
        if (p->ith == 0) {
            auto &ph = state->phases[u.label];
            ph.quant += std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
            ph.run += since(t1);
            ++ph.sends;
            failed = core_failed;
            if (!failed && !u.verified) {
                failed = !exact(u, g, m);
                u.verified = !failed;
                ++state->stats.checked;
            }
            u.pending = failed ? 0 : (1u << u.parts.size()) - 1;
            u.input = x;
            u.result = &g;
        }
        ggml_barrier(p->threadpool);
    }
    if (failed) {
        ggml_barrier(p->threadpool);
        if (p->ith == 0) {
            u.ready = false;    // esta unidad sigue en CPU hasta terminar
            ++state->stats.failed;
            std::fprintf(stderr, "RKNN %s: fallo de ejecución o de verificación, se usa CPU\n", u.label.c_str());
        }
        ggml_barrier(p->threadpool);
        return compute_bf16(p, op) || __real_ggml_cpu_extra_compute_forward(p, op);
    }
    const auto t2 = Clock::now();
    const int fine = s.dual ? active->rows : 0, M = active->rows + fine;
    auto *y = static_cast<float *>(op->data);
    for (int i = 0; i < kCores; ++i) {
        const int n0 = s.by_k ? 0 : s.cut[i], n1 = s.by_k ? u.n : s.cut[i + 1];
        const int from = std::max(n0, w.base), to = std::min(n1, w.base + w.n);
        if (from >= to) continue;
        dequant_c(static_cast<const int32_t *>(active->core[i].c->virt_addr) + (from - n0) * layout(M, kC, n1 - n0).col,
                  m0, m1, layout(M, kC, n1 - n0), to - from, active->sa.data(), &u.sb[from],
                  y + (from - w.base), w.n, s.by_k && i, fine);
    }
    ggml_barrier(p->threadpool);
    if (p->ith == 0) {
        u.pending &= ~bit;
        state->phases[u.label].dequant += since(t2);
        state->stats.warm_us += since(t0);
        ++state->stats.used;
    }
    if (state->check) {
        const size_t len = size_t(m) * w.n;
        if (p->ith == 0) state->reference.assign(y, y + len);
        ggml_barrier(p->threadpool);
        // BF16 se resuelve dentro del nodo estándar de ggml, no en los traits.
        if (w.type == GGML_TYPE_BF16) {
            const int cells = w.n / 4;
            mul_bf16(static_cast<const uint16_t *>(op->src[0]->data), w.k, cells * p->ith / p->nth * 4,
                     cells * (p->ith + 1) / p->nth * 4, static_cast<const float *>(x->data), m, y, w.n);
        } else __real_ggml_cpu_extra_compute_forward(p, op);
        ggml_barrier(p->threadpool);
        if (p->ith == 0) {
            double d = 0, n = 0;
            for (size_t i = 0; i < len; ++i) {
                const double e = y[i] - state->reference[i];
                d += e * e; n += double(y[i]) * y[i];
            }
            state->stats.worst_error = std::max(state->stats.worst_error, std::sqrt(d / std::max(n, 1e-30)));
            auto &e = state->errors[w.name];
            e.first += d; e.second += n;
            std::copy(state->reference.begin(), state->reference.end(), y);
        }
        ggml_barrier(p->threadpool);
    }
    return true;
}

void add(gguf_context *meta, const std::string &label, const std::vector<std::string> &names) {
    auto u = std::make_unique<Unit>();
    u->label = label;
    for (const auto &name : names) {
        const auto id = gguf_find_tensor(meta, name.c_str());
        if (id < 0) continue;
        const auto type = gguf_get_tensor_type(meta, id);
        const auto *ne = gguf_get_tensor_ne(meta, id);
        if ((type != GGML_TYPE_Q4_0 && type != GGML_TYPE_BF16) || ne[0] % kB || ne[1] % kB || ne[2] != 1 ||
            (u->k && u->k != ne[0])) return;
        auto w = std::make_unique<Weight>(Weight{name, type, gguf_get_data_offset(meta) + gguf_get_tensor_offset(meta, id),
                                                 int(ne[0]), int(ne[1]), u->n, u.get()});
        u->k = ne[0];
        u->n += ne[1];
        u->parts.push_back(w.get());
        state->weights[name] = std::move(w);
    }
    u->dual = listed("EDGE_NPU_DUAL", label, "ff,down,attn,out");
    if (!u->parts.empty()) state->units.push_back(std::move(u));
}

bool listed(const char *name, const std::string &label, const char *fallback) {
    const char *v = std::getenv(name);
    if (!v) v = fallback;
    return ("," + std::string(v) + ",").find("," + label + ",") != std::string::npos;
}
bool chosen(const std::string &label) { return listed("EDGE_NPU_UNITS", label, "ff,down,attn,out,ple"); }
} // namespace

// Con K grande la activación no cabe en la memoria interna de cada núcleo (384 KiB)
// y el rendimiento cae a un tercio. Repartir K lo evita.
bool split_k(int k) {
    const char *v = std::getenv("EDGE_NPU_KSPLIT");
    return k >= (v ? std::atoi(v) : 4096) || k > 8192;
}
// Tras un límite térmico el gobernador rknpu_ondemand deja la NPU a baja frecuencia
// aunque se enfríe. Solo se avisa: cambiarla es decisión del administrador.
void warn_clock() {
    unsigned long long now = 0, top = 0;
    std::ifstream("/sys/class/devfreq/fdab0000.npu/cur_freq") >> now;
    std::ifstream("/sys/class/devfreq/fdab0000.npu/max_freq") >> top;
    if (now && now < top / 2) std::fprintf(stderr, "RKNN: aviso, NPU a %llu MHz de %llu MHz\n", now / 1000000, top / 1000000);
}
static edge::LayerStream *stream = nullptr;
void edge_disk_stream(edge::LayerStream *s) { stream = s; }
void edge_draft_head(edge::DraftHead *h) { draft_head = h; }
void edge_fast_head(edge::FastHead *h) { fast_head = h; }
// Para medir calidad en un mismo proceso con y sin NPU.
void edge_npu_enable(bool on) { if (state) state->enabled = on && !state->freeing.joinable(); }
// Llamar si la KV cambia sin pasar por el grafo.
void edge_npu_kv_changed() { if (state && state->attention) state->attention->forget(); }
// Tras el prefill la NPU ya no interviene. Llamar sin ningún grafo en ejecución.
void edge_npu_release() { if (state) state->release(); }

Accelerator::Accelerator(const std::string &file, int block, uint64_t budget, bool automatic) {
    profiling = flag("EDGE_NPU_PROFILE", false);
    fast_bf16 = flag("EDGE_BF16", true);
    fast_attn = flag("EDGE_ATTN", true);
    if (!budget) return;
    const auto start = Clock::now();
    std::unique_ptr<gguf_context, decltype(&gguf_free)> meta(gguf_init_from_file(file.c_str(), {true, nullptr}), gguf_free);
    state = new State{};
    state->block = block;
    state->check = flag("EDGE_NPU_CHECK", false);
    if (const char *v = std::getenv("EDGE_NPU_AC")) state->native = std::string(v) != "norm";
    state->fd = open(file.c_str(), O_RDONLY | O_CLOEXEC);
    try {
        require(meta && state->fd >= 0, "no se pudo abrir el GGUF");
        if (chosen("ple")) add(meta.get(), "ple", {"per_layer_model_proj.weight"});
        for (int l = 0; l < kLayers; ++l) {
            const auto b = "blk." + std::to_string(l) + ".";
            if (chosen("ff")) add(meta.get(), "ff", {b + "ffn_gate.weight", b + "ffn_up.weight"});
            if (chosen("down")) add(meta.get(), "down", {b + "ffn_down.weight"});
            if (chosen("attn")) add(meta.get(), "attn", {b + "attn_q.weight", b + "attn_k.weight", b + "attn_v.weight"});
            if (chosen("out")) add(meta.get(), "out", {b + "attn_output.weight"});
        }
        std::vector<PlanUnit> plan;
        std::map<std::pair<int, int>, int> seen;
        uint64_t io = 0;
        for (auto &u : state->units) {
            plan.push_back({uint32_t(u->k), uint32_t(u->n), uint64_t(u->k) * u->n, 0, 0});
            // A y C del bloque completo cuentan contra el mismo presupuesto.
            if (!seen[{u->k, u->n}]++) io += uint64_t(block) * (u->dual ? 2 : 1) * (u->k + 4ull * u->n * (split_k(u->k) ? kCores : 1));
        }
        // Ajustado en la placa: CPU 154 GMAC/s; NPU con dos pasadas 600 GMAC/s y 300 us por envío.
        PlanCosts costs{154, 600, .4, 1.0, 300};
        if (!automatic) costs.cpu_gmacs = 1e-3;     // hybrid: todo lo que quepa
        edge_npu_plan(plan.data(), plan.size(), block, budget > io ? budget - io : 0, &costs);
        for (size_t i = 0; i < plan.size(); ++i) if (plan[i].selected) {
            Unit &u = *state->units[i];
            auto &shape = state->shapes[{u.k, u.n, u.dual}];
            if (!shape) {
                shape = std::make_unique<Shape>();
                shape->k = u.k; shape->n = u.n; shape->by_k = split_k(u.k); shape->dual = u.dual;
                require(edge_npu_split(shape->by_k ? u.k : u.n, kB, kCores, shape->cut), "partición");
            }
            u.shape = shape.get();
            load(u);
        }
        const char *from = std::getenv("EDGE_NPU_ATTN"), *mib = std::getenv("EDGE_NPU_ATTN_MIB");
        if (from) state->attention_from = std::atoll(from);
        if (fast_attn && state->attention_from) state->attention = std::make_unique<NpuAttention>(uint64_t(mib ? std::atoi(mib) : 256) << 20);
    } catch (const std::exception &e) {
        // Las unidades cargadas antes del fallo siguen siendo válidas.
        std::fprintf(stderr, "RKNN: %s. El resto se ejecuta en CPU.\n", e.what());
        ++state->stats.failed;
    }
    state->stats.prepare_us = since(start);
    warn_clock();
}

Accelerator::~Accelerator() {
    if (profiling) profile.dump();
    if (!state) return;
    if (profiling || state->check) {
        std::fprintf(stderr, "EDGENPU {\"load\":{\"alloc_us\":%llu,\"read_thread_us\":%llu,\"pack_thread_us\":%llu}",
                     (unsigned long long)alloc_us, (unsigned long long)read_us, (unsigned long long)pack_us);
        const char *sep = ",";
        for (auto &p : state->phases) {
            std::fprintf(stderr, "%s\"%s\":{\"sends\":%llu,\"quant_us\":%llu,\"run_us\":%llu,\"dequant_us\":%llu}", sep, p.first.c_str(),
                         (unsigned long long)p.second.sends, (unsigned long long)p.second.quant,
                         (unsigned long long)p.second.run, (unsigned long long)p.second.dequant);
            sep = ",";
        }
        for (auto &t : state->attention ? state->attention->times : state->attention_times)
            std::fprintf(stderr, ",\"attention_%d\":{\"ops\":%llu,\"tiles\":%llu,\"total_us\":%llu,\"refresh_us\":%llu,\"score_lane_us\":%llu,\"softmax_lane_us\":%llu,\"value_lane_us\":%llu,\"join_lane_us\":%llu}",
                         t.first, (unsigned long long)t.second.ops, (unsigned long long)t.second.tiles, (unsigned long long)t.second.total,
                         (unsigned long long)t.second.refresh, (unsigned long long)t.second.score, (unsigned long long)t.second.softmax,
                         (unsigned long long)t.second.value, (unsigned long long)t.second.join);
        std::fprintf(stderr, "}\n");
        for (auto &e : state->errors)
            std::fprintf(stderr, "EDGEERROR %s %.5f\n", e.first.c_str(), std::sqrt(e.second.first / std::max(e.second.second, 1e-30)));
    }
    delete state;
    state = nullptr;
}
NpuStats Accelerator::stats() const {
    if (!state) return {};
    auto s = state->stats;
    if (state->attention) s.bytes += state->attention->memory();
    return s;
}

extern "C" bool __wrap_ggml_cpu_extra_compute_forward(ggml_compute_params *p, ggml_tensor *op) {
    if (profiling && p->ith == 0) profile.mark(op);
    if (p->ith == 0) {
        track_kv(op);
        if (stream) stream->node(op);
    }
    if (auto *w = find(op)) return compute(p, op, *w);
    if (compute_draft_head(p, op) || compute_fast_head(p, op)) return true;
    return compute_bf16(p, op) || compute_tanh(p, op) || compute_attention(p, op) || __real_ggml_cpu_extra_compute_forward(p, op);
}
