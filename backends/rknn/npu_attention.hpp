// Atención del prefill en la NPU para contextos largos.
//
// Por tesela de R consultas x T claves:
//   1. NPU  C = Q K^T            INT8 x INT8 -> INT32
//   2. CPU  softmax de la tesela y pesos INT8 en dos pasadas
//   3. NPU  Y = P V              INT8 x INT8 -> INT32
//   4. CPU  unión de teselas por (máximo, suma), igual que attention_q8
// Cada carril (hilo) tiene contextos propios. Hay más carriles que núcleos A76:
// mientras uno espera a la NPU otro calcula, y ambas trabajan a la vez.
//
// La KV de ggml sigue siendo la fuente. Aquí hay una copia INT8 en memoria DMA
// que solo refresca las filas escritas por GGML_OP_SET_ROWS.
#pragma once
#include "attention.hpp"
#include "rknn_matmul_api.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace edge::npu {
class NpuAttention {
    static constexpr int T = 768, kLanes = 6, kCpu = 4, kMaxRows = 4096;
    // Las capas locales tienen una sola tesela de claves. Filas en cuatro partes: con tres, 15 % más lento.
    static int rows_for(int d) { return d > 256 ? 512 : 256; }      // múltiplo de 64

    struct Product {                // un MatMul con A y C propios
        rknn_matmul_ctx ctx{};
        rknn_matmul_io_attr io{};
        rknn_tensor_mem *a{}, *c{};
        std::unordered_map<const rknn_tensor_mem *, rknn_tensor_mem *> imported;
        const rknn_tensor_mem *bound{};
        bool made = false;
        void open(int M, int K, int N, int core) {
            rknn_matmul_info info{};
            info.M = M; info.K = K; info.N = N;
            info.type = RKNN_INT8_MM_INT8_TO_INT32;
            info.B_layout = RKNN_MM_LAYOUT_NATIVE;
            info.AC_layout = RKNN_MM_LAYOUT_NATIVE;
            if (rknn_matmul_create(&ctx, &info, &io)) throw std::runtime_error("atención: rknn_matmul_create");
            made = true;
            if (rknn_matmul_set_core_mask(ctx, rknn_core_mask(1 << core)) || int(io.A.size) != M * K ||
                int(io.C.size) != M * N * 4 || int(io.B.size) != K * N || io.B.n_dims != 4 || int(io.B.dims[0]) != N / kB)
                throw std::runtime_error("atención: diseño inesperado");
            a = rknn_create_mem2(ctx, io.A.size, RKNN_FLAG_MEMORY_CACHEABLE);
            c = rknn_create_mem2(ctx, io.C.size, RKNN_FLAG_MEMORY_CACHEABLE);
            if (!a || !c || rknn_matmul_set_io_mem(ctx, a, &io.A) || rknn_matmul_set_io_mem(ctx, c, &io.C))
                throw std::runtime_error("atención: memoria A/C");
        }
        bool run(rknn_tensor_mem *b) {
            if (bound != b) {
                auto &slot = imported[b];
                if (!slot) slot = rknn_create_mem_from_fd(ctx, b->fd, b->virt_addr, io.B.size, 0);
                if (!slot || rknn_matmul_set_io_mem(ctx, slot, &io.B)) return false;
                bound = b;
            }
            return !rknn_mem_sync(ctx, a, RKNN_MEMORY_SYNC_TO_DEVICE) && !rknn_matmul_run(ctx) &&
                   !rknn_mem_sync(ctx, c, RKNN_MEMORY_SYNC_FROM_DEVICE);
        }
        void drop() {
            for (auto &i : imported) if (i.second) rknn_destroy_mem(ctx, i.second);
            imported.clear();
            bound = nullptr;
        }
        ~Product() {
            if (!made) return;
            drop();
            if (a) rknn_destroy_mem(ctx, a);
            if (c) rknn_destroy_mem(ctx, c);
            rknn_matmul_destroy(ctx);
        }
    };
    struct Pair { Product score, value; std::vector<float> sq; uint64_t epoch = 0; int group = -1; };
    struct Lane { std::map<int, std::unique_ptr<Pair>> pairs; std::vector<float> top, sum, y; std::vector<const uint16_t *> mask; };
    struct Chunk { rknn_tensor_mem *k{}, *v{}; std::vector<float> sk, sv, gain; float peak = 1; bool touched = false; };
    struct Mirror {
        int d = 0;
        std::vector<Chunk> chunks;
        std::vector<uint8_t> stale[2];      // K y V
        bool verified = false;
    };

    Lane lanes[kLanes];
    std::map<const void *, std::unique_ptr<Mirror>> mirrors;                // por puntero de K
    std::unordered_map<const void *, std::pair<Mirror *, int>> owners;      // K o V de cada copia
    uint64_t budget, bytes = 0, epoch = 0;

    // Operación en curso.
    AttnJob job{};
    Mirror *mirror{};
    std::vector<std::pair<int, int>> dirty;
    std::atomic<int> next{0}, done{0};
    std::atomic<bool> bad{false};
    int tiles = 0, R = 0;
    uint64_t started = 0;
    std::vector<float> top, sum;
    std::mutex row_lock[kMaxRows / 64];

    // Carriles extra.
    std::vector<std::thread> helpers;
    std::mutex lock;
    std::condition_variable wake;
    uint64_t round = 0;
    bool quit = false, open = false;
    std::atomic<int> busy{0};

    Pair &pair(int lane, int d) {
        auto &p = lanes[lane].pairs[d];
        if (!p) {
            auto fresh = std::make_unique<Pair>();
            const int r = rows_for(d);
            fresh->score.open(r, d, T, lane % 3);
            fresh->value.open(2 * r, T, d, lane % 3);
            fresh->sq.resize(r);
            bytes += uint64_t(r) * (d + 4 * T + 2 * T + 8 * d);
            p = std::move(fresh);
        }
        return *p;
    }

    static uint64_t us() {
        return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    void refresh(int kind, int row) {
        Chunk &c = mirror->chunks[row / T];
        const int d = mirror->d, k = row % T;
        alignas(16) int8_t q[1024];
        const uint8_t *src = kind ? job.v + row * job.v_stride : job.k + row * job.k_stride;
        const float s = requant_q8(reinterpret_cast<const Q8Block *>(src), d / 32, q);
        if (!kind) {        // B = K: [clave/32][d/32][32 claves][32 d]
            c.sk[k] = s;
            int8_t *to = static_cast<int8_t *>(c.k->virt_addr) + size_t(k / 32) * 32 * d + k % 32 * 32;
            for (int b = 0; b < d / 32; ++b) std::memcpy(to + b * 1024, q + b * 32, 32);
        } else {            // B = V traspuesta: [d/32][clave/32][32 d][32 claves]
            c.sv[k] = s;
            int8_t *to = static_cast<int8_t *>(c.v->virt_addr) + size_t(k / 32) * 1024 + k % 32;
            for (int b = 0; b < d / 32; ++b) for (int e = 0; e < 32; ++e) to[size_t(b) * 32 * T + e * 32] = q[b * 32 + e];
        }
    }

    // Las salidas INT32 son exactas: basta recalcular unas celdas.
    bool exact(const Product &p, const rknn_tensor_mem *b, int M, int K, int N) const {
        const auto *A = static_cast<const int8_t *>(p.a->virt_addr), *B = static_cast<const int8_t *>(b->virt_addr);
        const auto *C = static_cast<const int32_t *>(p.c->virt_addr);
        for (int i = 0; i < 16; ++i) {
            const int m = i * 7919 % M, n = i * 4801 % N;
            int32_t s = 0;
            for (int k = 0; k < K; ++k)
                s += int(A[size_t(k / kA) * M * kA + m * kA + k % kA]) * B[size_t(n / kB) * kB * K + size_t(k / kB) * 1024 + n % kB * kB + k % kB];
            if (s != C[size_t(n / kC) * M * kC + m * kC + n % kC]) return false;
        }
        return true;
    }

    bool tile(int id, int t) {
        Lane &l = lanes[id];
        Pair &p = *l.pairs[mirror->d];
        const int groups = (job.nq + R - 1) / R, g = t % groups, part = t / groups, d = mirror->d;
        const int q0 = g * R, rows = std::min(R, job.nq - q0);
        Chunk &c = mirror->chunks[part];
        const int keys = int(std::min<int64_t>(T, job.nkv - int64_t(part) * T));
        l.top.resize(R); l.sum.resize(R); l.y.resize(size_t(64) * d); l.mask.assign(R, nullptr);
        bool any = !job.mask;
        for (int r = 0; r < rows && job.mask; ++r) {
            const uint16_t *m = job.mask[q0 + r] + part * T;
            uint16_t or_all = 0, and_all = 0xFFFF;
            for (int k = 0; k < keys; ++k) { or_all |= m[k]; and_all &= m[k]; }
            l.mask[r] = or_all ? m : nullptr;
            if (and_all != 0xFC00) any = true;
        }
        if (!any) return true;
        if (p.epoch != epoch || p.group != g) {
            auto *a = static_cast<int8_t *>(p.score.a->virt_addr);
            for (int r = 0; r < rows; r += 4) {     // filas no contiguas: de cuatro en cuatro como máximo
                for (int i = r; i < std::min(r + 4, rows); ++i) {
                    float s[4];
                    scale_a(job.q[q0 + i], 0, 0, 1, d, s);
                    quant_a(job.q[q0 + i], 0, 0, 1, {size_t(R), size_t(kA)}, d, a + i * kA, s);
                    p.sq[i] = s[0] * job.scale;
                }
            }
            p.epoch = epoch; p.group = g;
        }
        auto &clock = times.find(d)->second;
        const auto t0 = us();
        if (!p.score.run(c.k)) return false;
        const auto t1 = us();
        softmax_tile({static_cast<const int32_t *>(p.score.c->virt_addr), static_cast<int8_t *>(p.value.a->virt_addr),
                      R, T, rows, keys, p.sq.data(), c.sk.data(), c.gain.data(), l.mask.data(), l.top.data(), l.sum.data()});
        const auto t2 = us();
        if (!p.value.run(c.v)) return false;
        const auto t3 = us();
        if (t == 0 && !mirror->verified) {
            if (!exact(p.score, c.k, R, d, T) || !exact(p.value, c.v, 2 * R, T, d)) return false;
            mirror->verified = true;
        }
        const auto *y = static_cast<const int32_t *>(p.value.c->virt_addr);
        const float unit = c.peak / 127;
        // Bloques de 64 filas con candado propio. Cada carril empieza en uno distinto.
        const int blocks = (rows + 63) / 64;
        for (int i = 0; i < blocks; ++i) {
            const int r0 = (i + id) % blocks * 64, n = std::min(64, rows - r0);
            dequant_y(y, R, r0, n, d, unit, l.y.data());
            std::lock_guard<std::mutex> hold(row_lock[(q0 + r0) / 64]);
            for (int r = 0; r < n; ++r) {
                const int q = q0 + r0 + r;
                attention_join(top[q], sum[q], job.out[q], l.top[r0 + r], l.sum[r0 + r], &l.y[size_t(r) * d], d);
            }
        }
        clock.score += t1 - t0; clock.softmax += t2 - t1; clock.value += t3 - t2; clock.join += us() - t3;
        return true;
    }

    void work(int lane) {
        for (int t; (t = next++) < tiles;) {
            if (!bad && !tile(lane, t)) bad = true;
            ++done;
        }
    }

public:
    uint64_t sends = 0, refreshed = 0;
    // Tiempo por dimensión: total de la operación (hilo 0) y suma entre carriles por fase.
    struct Times { uint64_t ops = 0, tiles = 0, total = 0; std::atomic<uint64_t> refresh{0}, score{0}, softmax{0}, value{0}, join{0}; };
    std::map<int, Times> times;
    explicit NpuAttention(uint64_t limit) : budget(limit) {
        for (int i = kCpu; i < kLanes; ++i) helpers.emplace_back([this, i] {
            uint64_t seen = 0;
            for (;;) {
                {
                    std::unique_lock<std::mutex> hold(lock);
                    wake.wait(hold, [&] { return quit || (open && round != seen); });
                    if (quit) return;
                    seen = round;
                    ++busy;
                }
                work(i);
                --busy;
            }
        });
    }
    ~NpuAttention() {
        { std::lock_guard<std::mutex> hold(lock); quit = true; }
        wake.notify_all();
        for (auto &t : helpers) t.join();
        for (auto &l : lanes) for (auto &p : l.pairs) { p.second->score.drop(); p.second->value.drop(); }
        for (auto &m : mirrors) if (m.second) for (auto &c : m.second->chunks) {
            auto &p = *lanes[0].pairs[m.second->d];
            if (c.k) rknn_destroy_mem(p.score.ctx, c.k);
            if (c.v) rknn_destroy_mem(p.value.ctx, c.v);
        }
    }
    uint64_t memory() const { return bytes; }

    // SET_ROWS ha escrito filas de una KV.
    template <class I> void written(const void *base, const I *rows, int64_t n) {
        const auto it = owners.find(base);
        if (it == owners.end()) return;
        auto &s = it->second.first->stale[it->second.second];
        for (int64_t i = 0; i < n; ++i) if (size_t(rows[i]) < s.size()) s[rows[i]] = 1;
    }
    // La KV cambió por otra vía, por ejemplo al cargarla del disco.
    void forget() { for (auto &m : mirrors) if (m.second) for (auto &s : m.second->stale) std::fill(s.begin(), s.end(), 1); }

    // Hilo 0, con los demás detenidos. false: no cabe, usar CPU. Lanza si falla el driver.
    bool prepare(const AttnJob &j) {
        if (j.nq > kMaxRows || j.dk != j.dv || j.dk > 1024) return false;
        // Un carril extra puede llegar tarde a la operación anterior.
        { std::lock_guard<std::mutex> hold(lock); open = false; }
        while (busy) std::this_thread::yield();
        job = j;
        started = us();
        times[j.dk].ops++;
        R = rows_for(j.dk);
        const uint64_t need = (j.nkv + T - 1) / T;
        auto &slot = mirrors[j.k];
        const size_t have = slot ? slot->chunks.size() : 0;
        if (need > have && bytes + (need - have) * 2 * T * j.dk > budget) return false;
        for (int i = 0; i < kLanes; ++i) pair(i, j.dk);
        if (!slot) {
            slot = std::make_unique<Mirror>();
            slot->d = j.dk;
            owners[j.k] = {slot.get(), 0};
            owners[j.v] = {slot.get(), 1};
        }
        mirror = slot.get();
        auto &p = *lanes[0].pairs[j.dk];
        while (mirror->chunks.size() < need) {
            mirror->chunks.emplace_back();
            Chunk &c = mirror->chunks.back();
            c.k = rknn_create_mem2(p.score.ctx, p.score.io.B.size, RKNN_FLAG_MEMORY_CACHEABLE);
            c.v = rknn_create_mem2(p.value.ctx, p.value.io.B.size, RKNN_FLAG_MEMORY_CACHEABLE);
            if (!c.k || !c.v) throw std::runtime_error("atención: memoria KV");
            std::memset(c.k->virt_addr, 0, p.score.io.B.size);
            std::memset(c.v->virt_addr, 0, p.value.io.B.size);
            c.sk.assign(T, 1); c.sv.assign(T, 1); c.gain.assign(T, 1);
            bytes += 2 * T * uint64_t(j.dk);
            for (auto &s : mirror->stale) s.resize(mirror->chunks.size() * T, 1);
        }
        dirty.clear();
        for (int kind = 0; kind < 2; ++kind) for (int64_t i = 0; i < j.nkv; ++i) if (mirror->stale[kind][i]) {
            dirty.emplace_back(kind, int(i));
            mirror->stale[kind][i] = 0;
            mirror->chunks[i / T].touched = true;
        }
        refreshed += dirty.size();
        top.assign(j.nq, -std::numeric_limits<float>::infinity());
        sum.assign(j.nq, 0);
        tiles = int(need) * ((j.nq + R - 1) / R);
        done = 0;
        bad = false;
        ++epoch;
        return true;
    }
    void refresh_part(int ith, int nth) {
        for (size_t i = dirty.size() * ith / nth; i < dirty.size() * (ith + 1) / nth; ++i) refresh(dirty[i].first, dirty[i].second);
        for (int i = job.nq * ith / nth; i < job.nq * (ith + 1) / nth; ++i) std::fill(job.out[i], job.out[i] + job.dv, 0.f);
    }
    void launch() {         // hilo 0
        auto &p = *lanes[0].pairs[mirror->d];
        for (auto &c : mirror->chunks) if (c.touched) {
            c.touched = false;
            c.peak = *std::max_element(c.sv.begin(), c.sv.end());
            for (int k = 0; k < T; ++k) c.gain[k] = c.sv[k] / c.peak;
            if (rknn_mem_sync(p.score.ctx, c.k, RKNN_MEMORY_SYNC_TO_DEVICE) ||
                rknn_mem_sync(p.value.ctx, c.v, RKNN_MEMORY_SYNC_TO_DEVICE)) bad = true;
        }
        sends += 2 * tiles;
        times[mirror->d].tiles += tiles;
        times[mirror->d].refresh += us() - started;
        next = 0;
        { std::lock_guard<std::mutex> hold(lock); ++round; open = true; }
        wake.notify_all();
    }
    void run(int lane) { work(lane); while (done < tiles) std::this_thread::yield(); }
    bool finish(int ith, int nth) {
        if (!ith) times[mirror->d].total += us() - started;
        if (bad) return false;
        for (int i = job.nq * ith / nth; i < job.nq * (ith + 1) / nth; ++i) {
            const float s = sum[i] > 0 ? 1 / sum[i] : 0;
            for (int c = 0; c < job.dv; ++c) job.out[i][c] *= s;
        }
        return true;
    }
};
} // namespace edge::npu
