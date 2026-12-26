// Matrices INT8 de Qwen3.5, texto e imagen, que pueden calcular tanto la NPU como la CPU.
//
// Cada matriz se corta en bloques, repartidos entre los tres núcleos. La NPU tarda lo que
// tarda en cargar los pesos, unos 4,8 GB/s por núcleo, y en cada pasada solo cabe una A de
// 128 KiB. Por eso los trozos de K son de 1280 o 1536: entran 80 filas por pasada y manda
// el cálculo. La CPU usa los mismos pesos y diseños y da la misma salida entera, así que
// cualquiera de las dos puede hacer cada tesela.
//
//   A [K/16][M][16]    B [N/32][K/32][32][32] por bloque    C [N/4][M][4] por bloque, a sumar
#pragma once
#include "../../backends/rknn/kernels.hpp"
#include "kernels.hpp"
#include "ggml.h"
#ifdef EDGE_NPU2
#include "rknn_matmul_api.h"
#endif
#include <atomic>
#include <cstdlib>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace edge::qwen35 {
constexpr int kSizes[] = {64, 80}, kRows = 80;     // filas de una tesela en la NPU
constexpr int kCores = 3, kBlocks = 6;
constexpr size_t kKeep = 1 << 20;       // bytes de columnas sueltas que conserva cada matriz
constexpr size_t kPage = 4096;
inline void require(bool ok, const std::string &what) { if (!ok) throw std::runtime_error(what); }
struct Free { void operator()(void *p) const { std::free(p); } };
template <class T> using Buffer = std::unique_ptr<T[], Free>;
template <class T> Buffer<T> buffer(size_t n) {
    auto *p = static_cast<T *>(std::aligned_alloc(kPage, (n * sizeof(T) + kPage) / kPage * kPage));
    if (!p) throw std::bad_alloc();
    return Buffer<T>(p);
}

struct Block {
    int core, k, K, n, N;
    size_t at;                  // su C dentro del buffer del núcleo, en int32
#ifdef EDGE_NPU2
    struct Context {
        rknn_matmul_ctx ctx{};
        rknn_matmul_io_attr io{};
        std::vector<rknn_tensor_mem *> a, c;    // por ranura
        const void *unit{};
        int slot = -1;
    } npu[std::size(kSizes)];
#endif
};
struct Shape {
    int K, N;
    std::vector<Block> blocks;
    struct Span { int n0, n1; std::vector<int> blocks; };   // columnas que suman los mismos bloques
    std::vector<Span> spans;
    size_t c[kCores]{};         // int32 de C por núcleo

    Shape(int K, int N) : K(K), N(N) {
        require(K % 256 == 0 && N % 32 == 0 && N >= 96, "forma de matriz no admitida");
        auto add = [&](int core, int k, int width, int n, int cols) {
            blocks.push_back({core, k, width, n, cols, c[core]
#ifdef EDGE_NPU2
                , {}
#endif
            });
            c[core] += (size_t(cols) * kRows * 4 + kPage - 1) / kPage * kPage / 4;
        };
        // N entre núcleos si K es corta o la matriz ancha. Si no, K entre núcleos.
        const bool wide = N > K || K <= 1536;
        for (int i = 0; i < kCores; ++i) {
            const int all = wide ? K / 256 : N / 32, unit = wide ? 256 : 32;
            const auto cut = [&](int total, int j, int parts) { return (total * j + parts / 2) / parts; };
            if (wide) {
                const int parts = (K + 1535) / 1536, n0 = cut(N / 32, i, kCores) * 32, n1 = cut(N / 32, i + 1, kCores) * 32;
                for (int p = 0; p < parts; ++p) add(i, cut(all, p, parts) * unit, (cut(all, p + 1, parts) - cut(all, p, parts)) * unit, n0, n1 - n0);
                spans.push_back({n0, n1, {}});
            } else {
                const int parts = (K + kCores * 1536 - 1) / (kCores * 1536), total = parts * kCores;
                for (int p = i * parts; p < (i + 1) * parts; ++p) { const int k0 = cut(K / 256, p, total) * 256; add(i, k0, cut(K / 256, p + 1, total) * 256 - k0, 0, N); }
                if (!i) spans.push_back({0, N, {}});
            }
        }
        require(blocks.size() <= kBlocks, "matriz demasiado grande");
        for (auto &s : spans) for (int i = 0; i < int(blocks.size()); ++i) if (blocks[i].n <= s.n0 && s.n1 <= blocks[i].n + blocks[i].N) s.blocks.push_back(i);
    }
};

// Matrices con la misma entrada, una detrás de otra en N.
struct Unit {
    struct Source { std::string name; ggml_type type; uint64_t offset; int n; };
    std::string label;
    Shape *shape{};
    std::vector<Source> sources;
    std::vector<float> scale;                               // por columna
    int8_t *b[kBlocks]{};
    Buffer<int8_t> own[kBlocks];
#ifdef EDGE_NPU2
    rknn_tensor_mem *mem[kBlocks][std::size(kSizes)]{};
#endif
    int edges = kEdges;                                     // valores extremos que se apartan por fila
    bool turned = false;                                    // filas y entrada giradas (turn): no hay extremos que apartar
    bool npu = false;
    std::atomic<bool> checked{false};
    std::unique_ptr<std::atomic<const int8_t *>[]> columns; // por k, extraídas al usarse
    std::vector<uint8_t> hits, asked;                       // veces que se ha pedido cada k, y si está en camino
    std::atomic<int> cached{0};
    int users = 0;                                          // teselas entre su producto y su lectura
    ~Unit() { for (size_t k = 0; k < hits.size(); ++k) delete[] columns[k].load(); }
    // Sin teselas que las usen, suelta las columnas menos pedidas si pasan del límite.
    void trim() {
        if (users || size_t(cached) * shape->N <= kKeep) return;
        const int most = int(kKeep / 2 / shape->N);
        int count[256]{}, least = 255;
        for (auto h : hits) ++count[h];
        for (int sum = count[255]; least > 0 && sum + count[least - 1] <= most; sum += count[--least]) {}
        for (int k = 0; k < shape->K; ++k) {
            if (hits[k] < least) if (auto *w = columns[k].exchange(nullptr)) { delete[] w; --cached; }
            hits[k] /= 2;
        }
    }

    // Pesos de una dimensión de entrada, seguidos en N.
    const int8_t *column(int k) {
        const int8_t *had = columns[k].load(std::memory_order_acquire);
        if (had) return had;
        auto *w = new int8_t[shape->N];
        for (size_t i = 0; i < shape->blocks.size(); ++i) {
            const auto &x = shape->blocks[i];
            const int j = k - x.k;
            if (j < 0 || j >= x.K) continue;
            const int8_t *from = b[i] + j / 32 * 1024 + j % 32;
            for (int n = 0; n < x.N; n += 32, from += size_t(32) * x.K) for (int l = 0; l < 32; ++l) w[x.n + n + l] = from[l * 32];
        }
        if (columns[k].compare_exchange_strong(had, w, std::memory_order_acq_rel)) { ++cached; return w; }
        delete[] w;
        return had;
    }
};

// Memoria de trabajo de una tesela en curso.
struct Slot {
    int index = 0, size = 0;            // size: filas de la tesela, índice de kSizes
    int8_t *a{};
    int32_t *c[kCores]{}, *mine{};      // C de la NPU por núcleo y C calculada por la CPU
    bool cpu = false;                   // dónde está la última C
    Buffer<int8_t> own_a;
    Buffer<int32_t> own_c;
    Buffer<float> wide;                 // kRows filas de la matriz más ancha
    float scale[kRows], value[kRows][kMostEdges], ba[kRows][64];
    int16_t dim[kRows][kMostEdges];
#ifdef EDGE_NPU2
    rknn_tensor_mem *mem_a{}, *mem_c[kCores]{};
#endif
    // Hasta cuatro filas de activación a INT8. m múltiplo de 4. Modifica x.
    void quantize(const Unit &u, float *x, int m, int have) {
        const int K = u.shape->K;
        for (int r = 0; r < have; ++r) {
            if (u.turned) turn(x + size_t(r) * K, K);
            const float top = take_edges(x + size_t(r) * K, K, dim[m + r], value[m + r], u.turned ? 0 : u.edges);
            scale[m + r] = top > 0 ? top / 127.f : 1.f;
        }
        npu::quant_a(x, K, 0, have, {size_t(kSizes[size]), 16}, K, a + m * 16, scale + m);
    }
    // Columnas [n0, n0 + n) de la salida para la fila m. C está agrupada por columnas: conviene
    // leer pocas de todas las filas y después las siguientes.
    void read(Unit &u, int m, int n0, int n, float *y) const {
        const Shape &s = *u.shape;
        const int8_t *w[kMostEdges];
        const size_t M = kSizes[size];
        for (auto &span : s.spans) {
            const int from = std::max(n0, span.n0), to = std::min(n0 + n, span.n1);
            if (from >= to) continue;
            const int32_t *part[kBlocks];
            int parts = 0;
            if (cpu) part[parts++] = mine + from * M + m * 4;
            else for (int i : span.blocks) part[parts++] = c[s.blocks[i].core] + s.blocks[i].at + (from - s.blocks[i].n) * M + m * 4;
            if (u.turned) { to_float_plain(part, parts, M * 4, scale[m], &u.scale[from], to - from, y + (from - n0), m % 4 == 0); continue; }
            // Van de mayor a menor, con ceros al final.
            int edges = kEdges;
            while (edges < u.edges && value[m][edges] != 0) edges += 4;
            for (int e = 0; e < edges; ++e) w[e] = u.column(dim[m][e]) + from;
            to_float(part, parts, M * 4, scale[m], &u.scale[from], value[m], w, to - from, y + (from - n0), m % 4 == 0);
            if (edges > kEdges) add_edges(&u.scale[from], value[m] + kEdges, w + kEdges, edges - kEdges, to - from, y + (from - n0));
        }
    }
    void read_rows(Unit &u, int rows, int n0, int n, float *y, size_t stride) const {
        for (int c = 0; c < n; c += 128) for (int r = 0; r < rows; ++r) read(u, r, n0 + c, std::min(128, n - c), y + r * stride + c);
    }
};

// Parte de una tesela en la CPU: trozo i de chunks().
constexpr int kPanel = 64;
inline int panels(const Shape::Span &s) { return (s.n1 - s.n0 + kPanel - 1) / kPanel; }
inline int chunks(const Shape &s) { int n = 0; for (auto &x : s.spans) n += panels(x); return n; }
inline void multiply(const Unit &u, Slot &slot, int rows, int i) {
    const Shape &s = *u.shape;
    const auto *span = s.spans.data();
    for (; i >= panels(*span); ++span) i -= panels(*span);
    const int n0 = span->n0 + i * kPanel, n1 = std::min(n0 + kPanel, span->n1), M = kSizes[slot.size];
    bool add = false;
    for (int j : span->blocks) {
        const auto &x = s.blocks[j];
        mul_i8(slot.a + size_t(x.k) * M, M, rows, u.b[j], x.K, n0 - x.n, n1 - x.n, slot.mine + size_t(x.n) * M, add);
        add = true;
    }
}

#ifdef EDGE_NPU2
// Contextos RKNN: uno por bloque y número de filas.
class Npu {
    static constexpr int kKinds = std::size(kSizes);
    std::vector<Shape *> shapes;
    std::vector<Slot *> slots;
    std::vector<Unit *> units;
    rknn_matmul_ctx first() const { return shapes.front()->blocks.front().npu[0].ctx; }
public:
    std::atomic<uint64_t> bytes{0};
    // domain: espacio de direcciones de la NPU, de 4 GiB cada uno. El texto casi llena el suyo.
    Npu(std::vector<Shape *> list, std::vector<Slot *> work, int domain) : shapes(std::move(list)), slots(std::move(work)) {
        size_t a = 0, c[kCores]{};
        for (auto *s : shapes) {
            a = std::max(a, size_t(s->K) * kRows);
            for (int i = 0; i < kCores; ++i) c[i] = std::max(c[i], s->c[i] * 4);
            for (auto &x : s->blocks) for (int t = 0; t < kKinds; ++t) {
                auto &n = x.npu[t];
                rknn_matmul_info info{};
                info.M = kSizes[t]; info.K = x.K; info.N = x.N;
                info.type = RKNN_INT8_MM_INT8_TO_INT32;
                info.B_layout = RKNN_MM_LAYOUT_NATIVE;
                info.AC_layout = RKNN_MM_LAYOUT_NATIVE;
                info.iommu_domain_id = domain;
                require(!rknn_matmul_create(&n.ctx, &info, &n.io), "rknn_matmul_create");
                require(!rknn_matmul_set_core_mask(n.ctx, rknn_core_mask(1 << x.core)), "máscara de núcleo");
                const auto &A = n.io.A, &B = n.io.B, &C = n.io.C;
                require(A.n_dims == 3 && int(A.dims[0]) == x.K / 16 && int(A.dims[1]) == info.M && int(A.size) == info.M * x.K &&
                        B.n_dims == 4 && int(B.dims[0]) == x.N / 32 && int(B.dims[1]) == x.K / 32 && int(B.size) == x.K * x.N &&
                        C.n_dims == 3 && int(C.dims[0]) == x.N / 4 && int(C.dims[1]) == info.M && int(C.size) == info.M * x.N * 4, "diseño nativo inesperado");
            }
        }
        for (auto *t : slots) {
            t->mem_a = rknn_create_mem2(first(), a, RKNN_FLAG_MEMORY_CACHEABLE);
            require(t->mem_a && t->mem_a->virt_addr, "reserva A");
            t->a = static_cast<int8_t *>(t->mem_a->virt_addr);
            bytes += a;
            for (int i = 0; i < kCores; ++i) {
                t->mem_c[i] = rknn_create_mem2(first(), c[i], RKNN_FLAG_MEMORY_CACHEABLE);
                require(t->mem_c[i] && t->mem_c[i]->virt_addr, "reserva C");
                t->c[i] = static_cast<int32_t *>(t->mem_c[i]->virt_addr);
                bytes += c[i];
            }
            for (auto *s : shapes) for (auto &x : s->blocks) for (int k = 0; k < kKinds; ++k) {
                auto &n = x.npu[k];
                auto view = [&](rknn_tensor_mem *m, size_t offset, size_t size) {
                    auto *v = rknn_create_mem_from_fd(n.ctx, m->fd, m->virt_addr, size, offset);
                    require(v, "vista de A/C");
                    return v;
                };
                n.a.push_back(view(t->mem_a, size_t(x.k) * kSizes[k], n.io.A.size));
                n.c.push_back(view(t->mem_c[x.core], x.at * 4, n.io.C.size));
            }
        }
    }
    ~Npu() {
        for (auto *u : units) for (size_t i = 0; i < u->shape->blocks.size(); ++i) for (int k = kKinds; k--;)
            if (u->mem[i][k]) rknn_destroy_mem(u->shape->blocks[i].npu[k].ctx, u->mem[i][k]);
        for (auto *s : shapes) for (auto &x : s->blocks) for (auto &n : x.npu) {
            for (auto *m : n.a) rknn_destroy_mem(n.ctx, m);
            for (auto *m : n.c) rknn_destroy_mem(n.ctx, m);
        }
        if (!shapes.empty()) for (auto *t : slots) {
            if (t->mem_a) rknn_destroy_mem(first(), t->mem_a);
            for (auto *m : t->mem_c) if (m) rknn_destroy_mem(first(), m);
        }
        for (auto *s : shapes) for (auto &x : s->blocks) for (auto &n : x.npu) if (n.ctx) rknn_matmul_destroy(n.ctx);
    }
    bool reserve(Unit &u) {
        units.push_back(&u);
        for (size_t i = 0; i < u.shape->blocks.size(); ++i) {
            auto &x = u.shape->blocks[i];
            const size_t size = size_t(x.K) * x.N;
            auto *m = u.mem[i][0] = rknn_create_mem2(x.npu[0].ctx, size, RKNN_FLAG_MEMORY_CACHEABLE);
            if (!m || !m->virt_addr) return false;
            for (int k = 1; k < kKinds; ++k) if (!(u.mem[i][k] = rknn_create_mem_from_fd(x.npu[k].ctx, m->fd, m->virt_addr, size, 0))) return false;
            u.b[i] = static_cast<int8_t *>(m->virt_addr);
            bytes += size;
        }
        return true;
    }
    bool publish(Unit &u) {
        for (size_t i = 0; i < u.shape->blocks.size(); ++i)
            if (rknn_mem_sync(u.shape->blocks[i].npu[0].ctx, u.mem[i][0], RKNN_MEMORY_SYNC_TO_DEVICE)) return false;
        return u.npu = true;
    }
    // Los bloques de un núcleo. Los envía siempre el mismo hilo.
    static bool run(Unit &u, Slot &slot, int core) {
        for (size_t i = 0; i < u.shape->blocks.size(); ++i) {
            auto &x = u.shape->blocks[i];
            if (x.core != core) continue;
            auto &n = x.npu[slot.size];
            if (n.slot != slot.index) {
                if (rknn_matmul_set_io_mem(n.ctx, n.a[slot.index], &n.io.A) || rknn_matmul_set_io_mem(n.ctx, n.c[slot.index], &n.io.C)) return false;
                n.slot = slot.index;
            }
            if (n.unit != &u) {
                if (rknn_matmul_set_io_mem(n.ctx, u.mem[i][slot.size], &n.io.B)) return false;
                n.unit = &u;
            }
            if (rknn_mem_sync(n.ctx, n.a[slot.index], RKNN_MEMORY_SYNC_TO_DEVICE) || rknn_matmul_run(n.ctx) ||
                rknn_mem_sync(n.ctx, n.c[slot.index], RKNN_MEMORY_SYNC_FROM_DEVICE)) return false;
        }
        return true;
    }
    // C es exacta: basta recalcular unas celdas. all: la compara entera (diagnóstico).
    static bool exact(const Unit &u, Slot &slot, int rows, bool all) {
        const Shape &s = *u.shape;
        const int M = kSizes[slot.size];
        if (all) {
            for (int i = 0; i < chunks(s); ++i) multiply(u, slot, rows, i);
            for (auto &span : s.spans) for (int n = span.n0; n < span.n1; n += 4) for (int j = 0; j < rows * 4; ++j) {
                int32_t sum = 0;
                for (int i : span.blocks) sum += slot.c[s.blocks[i].core][s.blocks[i].at + size_t(n - s.blocks[i].n) * M + j];
                if (sum != slot.mine[size_t(n) * M + j]) return false;
            }
            return true;
        }
        for (int t = 0; t < 12; ++t) {
            const int i = t % s.blocks.size();
            const auto &x = s.blocks[i];
            const int m = (t * 37 + 5) % rows, n = (t * 1009 + 13) % x.N;
            const int8_t *a = slot.a + size_t(x.k) * M, *b = u.b[i] + size_t(n / 32) * 32 * x.K + n % 32 * 32;
            int32_t sum = 0;
            for (int k = 0; k < x.K; ++k) sum += int(a[size_t(k / 16) * 16 * M + m * 16 + k % 16]) * b[size_t(k / 32) * 1024 + k % 32];
            if (sum != slot.c[x.core][x.at + size_t(n / 4) * M * 4 + m * 4 + n % 4]) return false;
        }
        return true;
    }
};
#endif
} // namespace edge::qwen35
