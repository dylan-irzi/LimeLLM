// Reparto del trabajo entre NPU y CPU, común al modelo de texto y al codificador de imágenes.
//
// La entrada se corta en teselas de 64 u 80 filas. Cada una avanza por etapas de CPU separadas
// por productos de matrices, sin esperar a las demás salvo donde el modelo lo exige. Así la NPU
// tiene trabajo de unas mientras la CPU prepara otras.
//
// Los productos van a una cola de la NPU. Mientras calcula, los hilos ociosos preparan los pesos
// sueltos que hará falta sumar a su resultado. La CPU no la ayuda: leería los mismos pesos y ambas
// se quitarían ancho de banda. Si la NPU falla, la CPU los hace todos con los mismos pesos y el
// mismo resultado.
#pragma once
#include "matrices.hpp"
#include "gguf.h"
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <fcntl.h>
#include <linux/futex.h>
#include <mutex>
#include <sched.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>

namespace edge::qwen35 {
#if defined(__aarch64__)
using half = __fp16;
#else
using half = float;
#endif
inline int setting(const char *name, int fallback) { const char *v = std::getenv(name); return v ? std::atoi(v) : fallback; }

struct Stats { uint64_t npu_bytes, cpu_bytes, npu_jobs, cpu_jobs, checked, failed; double npu_ms, idle_ms, load_ms; };

// Metadatos y tensores de un GGUF. Las claves llevan delante el prefijo del modelo.
class File {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> meta;
    std::string prefix;
    int fd = -1;
public:
    File(const std::string &path, std::string prefix) : meta(gguf_init_from_file(path.c_str(), {true, nullptr}), gguf_free), prefix(std::move(prefix)) {
        fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (meta && fd >= 0) return;
        if (fd >= 0) close(fd);
        throw std::runtime_error("No se pudo abrir " + path);
    }
    File(const File &) = delete;
    ~File() { close(fd); }
    const gguf_context *get() const { return meta.get(); }
    int64_t key(const std::string &k) const { const auto id = gguf_find_key(get(), (prefix + k).c_str()); require(id >= 0, "falta " + prefix + k); return id; }
    int number(const std::string &k) const { return int(gguf_get_val_u32(get(), key(k))); }
    float real(const std::string &k) const { return gguf_get_val_f32(get(), key(k)); }
    bool has(const std::string &tensor) const { return gguf_find_tensor(get(), tensor.c_str()) >= 0; }
    int64_t find(const std::string &name, std::initializer_list<int64_t> ne) const {
        const auto id = gguf_find_tensor(get(), name.c_str());
        require(id >= 0, "falta " + name);
        int i = 0;
        for (auto n : ne) require(gguf_get_tensor_ne(get(), id)[i++] == n, name + ": tamaño inesperado");
        return id;
    }
    ggml_type type(int64_t id) const { return gguf_get_tensor_type(get(), id); }
    uint64_t where(int64_t id) const { return gguf_get_data_offset(get()) + gguf_get_tensor_offset(get(), id); }
    void fetch(void *to, size_t bytes, uint64_t offset) const {
        for (size_t at = 0; at < bytes;) {
            const auto got = pread(fd, static_cast<char *>(to) + at, bytes - at, offset + at);
            require(got > 0, "lectura del GGUF");
            at += got;
        }
    }
    void soon(uint64_t offset, size_t bytes) const { posix_fadvise(fd, offset, bytes, POSIX_FADV_WILLNEED); }
    // Cualquier tipo, convertido a F32.
    std::vector<float> floats(const std::string &name, std::initializer_list<int64_t> ne) const {
        const auto id = find(name, ne);
        std::vector<char> raw(gguf_get_tensor_size(get(), id));
        fetch(raw.data(), raw.size(), where(id));
        std::vector<float> v(raw.size() / ggml_type_size(type(id)));
        if (type(id) == GGML_TYPE_F32) std::memcpy(v.data(), raw.data(), raw.size());
        else { require(type(id) == GGML_TYPE_F16 || type(id) == GGML_TYPE_BF16, name + ": se esperaba F16, BF16 o F32"); ggml_get_type_traits(type(id))->to_float(raw.data(), v.data(), v.size()); }
        return v;
    }
    std::vector<float> vector(const std::string &name, std::initializer_list<int64_t> ne) const {
        const auto id = find(name, ne);
        require(type(id) == GGML_TYPE_F32, name + ": se esperaba F32");
        std::vector<float> v(gguf_get_tensor_size(get(), id) / 4);
        fetch(v.data(), v.size() * 4, where(id));
        return v;
    }
    std::vector<uint16_t> halves(const std::string &name, std::initializer_list<int64_t> ne) const {
        const auto id = find(name, ne);
        require(type(id) == GGML_TYPE_BF16, name + ": se esperaba BF16");
        std::vector<uint16_t> v(gguf_get_tensor_size(get(), id) / 2);
        fetch(v.data(), v.size() * 2, where(id));
        return v;
    }
};

// Un producto que no es de una matriz de pesos, como la atención de gemma4/npu_attention.hpp.
struct Product {
    virtual ~Product() = default;
    virtual bool device() const = 0;                // si la NPU puede hacerlo
    virtual const char *label() const = 0;
    virtual int chunks(const Slot &s) const = 0;    // trozos en la CPU
    virtual void multiply(Slot &s, int chunk) = 0;
    virtual bool exact(const Slot &s) const = 0;    // comprueba unas celdas
#ifdef EDGE_NPU2
    virtual bool run(Slot &s, int core) = 0;        // la parte de un núcleo, siempre en el mismo hilo
#endif
};

class Runner {
protected:
    using Clock = std::chrono::steady_clock;
    static double ms(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
    static constexpr int kStep = 8, kWide = 256, kMaxStages = 16;   // filas y columnas por trozo

    struct Tile {
        int base = 0, rows = 0, index = 0, layer = 0, size = 0, stage = 0;
        Slot *slot{};
        Unit *job{};
        Product *other{};                           // en lugar de job
        bool matmul = false;                        // la etapa en curso es un producto en la CPU
        int count = 0, next = 0;
        std::atomic<int> left{0};
    };

    // ---- Lo que define cada modelo ----
    // Las cuatro primeras se llaman con el cerrojo.
    virtual int pieces(const Tile &t) const = 0;    // trozos en que se reparte la etapa
    virtual int urgency(const Tile &t) const = 0;   // etapas que quedan hasta el siguiente producto
    virtual void advance(Tile &t) = 0;              // la etapa ha terminado
    virtual bool hold(Tile &) { return false; }     // la tesela debe esperar a otras: advance la reanudará
    virtual void stage(Tile &t, int chunk, float *scratch, std::vector<float> &work) = 0;
    virtual const char *name(int stage) const = 0;

    const Clock::time_point born = Clock::now();
    File file;
    const int threads, domain;                      // domain: espacio de direcciones de la NPU
    std::vector<std::unique_ptr<Shape>> shapes;     // antes que las matrices, que los consultan al destruirse
    std::vector<std::unique_ptr<Unit>> units;
    std::vector<std::unique_ptr<Slot>> slots;
    std::vector<std::unique_ptr<Tile>> tiles;

private:
    uint64_t cpu_bytes = 0;
#ifdef EDGE_NPU2
    std::unique_ptr<Npu> npu;
#endif
    std::atomic<bool> npu_ok{false};
    Stats count{};
    std::atomic_flag gate = ATOMIC_FLAG_INIT;
    std::atomic<uint32_t> version{0};               // cambia cuando aparece trabajo
    std::atomic<int> sleepers{0};
    std::vector<Tile *> ready;                      // con trozos por repartir
    std::deque<Tile *> jobs, waiting;               // productos sin empezar, teselas sin ranura
    std::deque<std::pair<Unit *, int>> columns;     // columnas de pesos que harán falta
    std::vector<Slot *> spare;
    struct Run { Tile *tile{}; std::atomic<int> left{0}; std::atomic<bool> bad{false}; } ring[32];
    uint64_t taken = 0;
    std::mutex sleep;
    std::condition_variable wake, done;
    uint64_t round = 0;
    std::atomic<bool> running{false};
    bool quit = false;
    size_t scratch_size = 0;
    std::vector<std::thread> workers, lanes;
    std::atomic<uint64_t> npu_us{0}, idle_us{0}, spent[kMaxStages + 2]{};
    const bool check_all = setting("EDGE_NPU_CHECK", 0);    // diagnóstico: compara todas las salidas de la NPU

    static void relax() {
#if defined(__aarch64__)
        __asm__ volatile("yield");
#else
        std::this_thread::yield();
#endif
    }
    // Espera a que version deje de ser was: gira un momento y después duerme, que la placa se calienta.
    void idle(uint32_t was) {
        const auto from = Clock::now();
        while (running && version == was) {
            for (int i = 0; i < 64 && running && version == was; ++i) relax();
            if (Clock::now() - from < std::chrono::microseconds(50)) continue;
            ++sleepers;
            if (running) syscall(SYS_futex, reinterpret_cast<uint32_t *>(&version), FUTEX_WAIT_PRIVATE, was, nullptr, nullptr, 0);
            --sleepers;
        }
    }
    void announce() {
        ++version;
        if (sleepers) syscall(SYS_futex, reinterpret_cast<uint32_t *>(&version), FUTEX_WAKE_PRIVATE, 1 << 30, nullptr, nullptr, 0);
    }
    void lock() { while (gate.test_and_set(std::memory_order_acquire)) relax(); }
    void unlock() { gate.clear(std::memory_order_release); }

    // Las funciones siguientes se llaman con el cerrojo.
    void offer(Tile &t, int chunks) {
        t.count = chunks; t.next = 0; t.left = chunks;
        ready.push_back(&t);
        announce();
    }
    void on_cpu(Tile &t) { t.matmul = true; offer(t, t.other ? t.other->chunks(*t.slot) : chunks(*t.job->shape)); }
    void complete(Tile &t) {
        if (t.matmul) { t.slot->cpu = true; ++count.cpu_jobs; start(t, t.stage); return; }
        t.other = nullptr;
        if (t.job) {                                // ya se ha leído su resultado
            --t.job->users;
            t.job->trim();
            t.job = nullptr;
        }
        advance(t);
    }

protected:
    void start(Tile &t, int stage) {
        t.stage = stage;
        t.matmul = false;
        if (!t.slot) {
            if (spare.empty()) { waiting.push_back(&t); return; }
            t.slot = spare.back();
            spare.pop_back();
            t.slot->size = t.size;
        }
        if (!hold(t)) offer(t, pieces(t));
    }
    void give_back(Tile &t) {
        spare.push_back(t.slot);
        t.slot = nullptr;
        if (waiting.empty()) return;
        Tile *w = waiting.front();
        waiting.pop_front();
        start(*w, w->stage);
    }
    // La tesela sigue en stage cuando el producto termine.
    void multiply_then(Tile &t, Unit &u, int stage) {
        t.job = &u;
        t.stage = stage;
        ++u.users;
        if (!u.turned) for (int m = 0; m < t.rows; ++m) for (int e = 0; e < u.edges; ++e) {
            const int k = t.slot->dim[m][e];
            u.hits[k] += u.hits[k] < 255;
            if (!u.asked[k] && !u.columns[k]) { u.asked[k] = 1; columns.push_back({&u, k}); }
        }
        if (npu_ok && u.npu) { jobs.push_back(&t); announce(); }
        else on_cpu(t);
    }
    void multiply_then(Tile &t, Product &p, int stage) {
        t.other = &p;
        t.stage = stage;
        if (npu_ok && p.device()) { jobs.push_back(&t); announce(); }
        else on_cpu(t);
    }
    bool has_npu() const { return npu_ok; }
    void finish() { std::lock_guard l(sleep); running = false; announce(); done.notify_all(); }

    // Teselas para rows filas. Las de 80 cuestan 9 y las de 64, 8: gana el reparto más barato.
    void cut(int rows) {
        int large = 0, n = 0, best = 1 << 30;
        for (int l = 0; l <= (rows + kRows - 1) / kRows; ++l) {
            const int small = (std::max(0, rows - l * kRows) + kSizes[0] - 1) / kSizes[0], cost = l * 9 + small * 8;
            if (cost < best) { best = cost; large = l; n = l + small; }
        }
        tiles.clear();
        for (int at = 0, i = 0; i < n; ++i) {
            tiles.push_back(std::make_unique<Tile>());
            auto &t = *tiles.back();
            t.size = i < large;
            t.base = at; t.rows = std::min(kSizes[t.size], rows - at); t.index = i;
            at += t.rows;
        }
    }
    // Lanza todas las teselas en la etapa first y espera a finish().
    void run(int first) {
        spare.clear();
        for (auto &s : slots) spare.push_back(s.get());
        std::unique_lock l(sleep);
        lock();
        for (auto &c : columns) c.first->asked[c.second] = 0;
        columns.clear();
        for (auto &t : tiles) start(*t, first);
        unlock();
        running = true;
        ++round;
        wake.notify_all();
        done.wait(l, [&] { return !running; });
    }

private:
    // Un trozo de una tesela o, si no hay ninguno, una columna.
    bool grab(Tile *&t, int &chunk, Unit *&u) {
        t = nullptr;
        u = nullptr;
        lock();
        if (ready.empty() && !jobs.empty() && !npu_ok) {
            Tile *j = jobs.front();
            jobs.pop_front();
            on_cpu(*j);
        }
        // Primero lo que antes da trabajo a la NPU.
        Tile *best = nullptr;
        int least = 0;
        for (auto *r : ready) if (const int far = r->matmul ? 99 : urgency(*r); !best || far < least) { best = r; least = far; }
        if (best) {
            t = best;
            chunk = best->next++;
            if (best->next == best->count) ready.erase(std::find(ready.begin(), ready.end(), best));
        } else while (!columns.empty() && !u) {
            u = columns.front().first;
            chunk = columns.front().second;
            columns.pop_front();
            u->asked[chunk] = 0;
            if (!u->users) u = nullptr;
        }
        unlock();
        return t || u;
    }
    void work() {
        std::vector<float> scratch(scratch_size), rows;
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock l(sleep);
                wake.wait(l, [&] { return quit || round != seen; });
                if (quit) return;
                seen = round;
            }
            while (running) {
                const uint32_t was = version;
                Tile *t;
                Unit *u;
                int chunk;
                if (!grab(t, chunk, u)) {
                    const auto from = Clock::now();
                    idle(was);
                    idle_us += uint64_t(ms(from) * 1000);
                    continue;
                }
                const auto from = Clock::now();
                const int kind = u ? kMaxStages + 1 : t->matmul ? kMaxStages : t->stage;
                if (u) u->column(chunk);
                else if (t->matmul && t->other) t->other->multiply(*t->slot, chunk);
                else if (t->matmul) multiply(*t->job, *t->slot, t->rows, chunk);
                else stage(*t, chunk, scratch.data(), rows);
                spent[kind] += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - from).count());
                if (t && t->left.fetch_sub(1, std::memory_order_acq_rel) == 1) { lock(); complete(*t); unlock(); }
            }
        }
    }
#ifdef EDGE_NPU2
    void lane(int core) {
        cpu_set_t mine, rest;
        CPU_ZERO(&rest);
        if (!sched_getaffinity(0, sizeof mine, &mine)) {
            for (int c = 0; c < int(sysconf(_SC_NPROCESSORS_CONF)); ++c) if (!CPU_ISSET(c, &mine)) CPU_SET(c, &rest);
            if (CPU_COUNT(&rest)) sched_setaffinity(0, sizeof rest, &rest);
        }
        uint64_t mark = 0, seen = 0;
        for (;;) {
            {
                std::unique_lock l(sleep);
                wake.wait(l, [&] { return quit || round != seen; });
                if (quit) return;
                seen = round;
            }
            while (running) {
                const uint32_t was = version;
                Run *r = nullptr;
                lock();
                if (mark == taken && npu_ok && !jobs.empty() && !ring[mark % 32].left) {
                    r = &ring[taken++ % 32];
                    r->tile = jobs.front();
                    jobs.pop_front();
                    r->left = kCores;
                    r->bad = false;
                    announce();
                } else if (mark < taken) r = &ring[mark % 32];
                unlock();
                if (!r) { idle(was); continue; }
                ++mark;
                Tile &t = *r->tile;
                const auto from = Clock::now();
                if (!(t.other ? t.other->run(*t.slot, core) : Npu::run(*t.job, *t.slot, core))) r->bad = true;
                if (core == 0) npu_us += uint64_t(ms(from) * 1000);
                if (r->left.fetch_sub(1, std::memory_order_acq_rel) != 1) continue;
                bool ok = !r->bad;
                if (ok && t.other) { ok = t.other->exact(*t.slot); ++count.checked; }
                else if (ok && (!t.job->checked.exchange(true) || check_all)) { ok = Npu::exact(*t.job, *t.slot, t.rows, check_all); ++count.checked; }
                lock();
                if (ok) { ++count.npu_jobs; t.slot->cpu = false; start(t, t.stage); }
                else {
                    if (npu_ok.exchange(false)) std::fprintf(stderr, "RKNN %s: fallo de ejecución o de verificación, sigue en CPU\n", t.other ? t.other->label() : t.job->label.c_str());
                    ++count.failed;
                    on_cpu(t);
                }
                unlock();
            }
        }
    }
#endif

    // ---- Carga ----
    void load(Unit &u) {
        const Shape &s = *u.shape;
        u.scale.resize(s.N);
        u.columns = std::make_unique<std::atomic<const int8_t *>[]>(s.K);
        u.hits.resize(s.K);
        u.asked.resize(s.K);
        struct Chunk { const Unit::Source *from; int n0, n, base; };
        std::vector<Chunk> list;
        int base = 0;
        for (auto &f : u.sources) { for (int n = 0; n < f.n; n += 128) list.push_back({&f, n, std::min(128, f.n - n), base}); base += f.n; }
        std::atomic<int> next{0};
        std::atomic<bool> ok{true};
        auto body = [&] {
            std::vector<char> raw;
            std::vector<float> f(size_t(32) * s.K);
            for (int i; (i = next++) < int(list.size());) try {
                const auto &c = list[i];
                const size_t row = ggml_row_size(c.from->type, s.K);
                raw.resize(row * c.n);
                file.fetch(raw.data(), raw.size(), c.from->offset + c.n0 * row);
                for (int n = 0; n < c.n; n += 32) {
                    const int col = c.base + c.n0 + n;
                    for (int j = 0; j < 32; ++j) {
                        float *to = &f[size_t(j) * s.K];
                        ggml_get_type_traits(c.from->type)->to_float(&raw[(n + j) * row], to, s.K);
                        if (u.turned) turn(to, s.K);
                        const float top = npu::peak(to, s.K);
                        u.scale[col + j] = top > 0 ? top / 127.f : 1.f;
                    }
                    for (size_t j = 0; j < s.blocks.size(); ++j) {
                        const auto &x = s.blocks[j];
                        if (col >= x.n && col < x.n + x.N) npu::pack_f32_group(f.data(), s.K, x.k, x.K, &u.scale[col], u.b[j] + size_t(col - x.n) * x.K);
                    }
                }
            } catch (const std::exception &) { ok = false; }
        };
        std::vector<std::thread> pool;
        for (int i = 1; i < threads; ++i) pool.emplace_back(body);
        body();
        for (auto &t : pool) t.join();
        require(ok, "lectura de " + u.sources.front().name);
    }

protected:
    Runner(const std::string &path, const std::string &prefix, int threads, int domain) : file(path, prefix), threads(threads), domain(domain) {
        for (int i = 0; i < setting("EDGE_SLOTS", 6); ++i) { slots.push_back(std::make_unique<Slot>()); slots[i]->index = i; }
    }
    // Matrices con la misma entrada de K valores y sus salidas una detrás de otra. most: si no es 0, solo
    // se usan las primeras salidas de cada una.
    Unit *unit(const std::string &label, int K, const std::vector<std::pair<std::string, int>> &parts, int most = 0) {
        auto u = std::make_unique<Unit>();
        u->label = label;
        int N = 0;
        for (auto &p : parts) {
            const auto id = file.find(p.first, {K, p.second});
            require(ggml_get_type_traits(file.type(id))->to_float, p.first + ": tipo no admitido");
            const int n = most ? std::min(most, p.second) : p.second;
            u->sources.push_back({p.first, file.type(id), file.where(id), n});
            N += n;
        }
        for (auto &s : shapes) if (s->K == K && s->N == N) u->shape = s.get();
        if (!u->shape) { shapes.push_back(std::make_unique<Shape>(K, N)); u->shape = shapes.back().get(); }
        units.push_back(std::move(u));
        return units.back().get();
    }
    // Bytes de matrices, ranuras (A, C de la NPU, C de la CPU y activaciones) y columnas sueltas.
    uint64_t footprint() const {
        uint64_t need = 0, slot = 0;
        for (auto &u : units) {
            const uint64_t K = u->shape->K, N = u->shape->N;
            need += K * N + 2 * std::min<uint64_t>(kKeep, K * N);
            slot = std::max(slot, kRows * (5 * K + 4 * N * (1 + (N > K ? (K + 1535) / 1536 : 3))));
        }
        return need + slots.size() * slot;
    }
    // Reserva la memoria, lee las matrices y lanza los hilos. budget: bytes de memoria de la NPU.
    // Las matrices que no quepan, o todas con 0, van a la CPU. scratch: valores F32 por hilo.
    void prepare(uint64_t budget, size_t scratch) {
        size_t a = 0, c = 0;
        for (auto &s : shapes) { a = std::max(a, size_t(s->K) * kRows); c = std::max(c, size_t(s->N) * kRows); }
        for (auto &s : slots) { s->own_c = buffer<int32_t>(c); s->mine = s->own_c.get(); s->wide = buffer<float>(a); }
#ifdef EDGE_NPU2
        if (budget) try {
            std::vector<Shape *> list;
            std::vector<Slot *> all;
            for (auto &s : shapes) list.push_back(s.get());
            for (auto &s : slots) all.push_back(s.get());
            npu = std::make_unique<Npu>(list, all, domain);
        } catch (const std::exception &e) {
            std::fprintf(stderr, "RKNN: %s. Todo se calcula en la CPU.\n", e.what());
            ++count.failed;
        }
#else
        (void)budget;
#endif
        for (auto &s : slots) if (!s->a) { s->own_a = buffer<int8_t>(a); s->a = s->own_a.get(); }
        for (auto &u : units) {
            const Shape &s = *u->shape;
            bool device = false;
#ifdef EDGE_NPU2
            device = npu && npu->bytes + uint64_t(s.K) * s.N <= budget && npu->reserve(*u);
#endif
            if (!device) for (size_t i = 0; i < s.blocks.size(); ++i) {
                const size_t size = size_t(s.blocks[i].K) * s.blocks[i].N;
                u->own[i] = buffer<int8_t>(size);
                u->b[i] = u->own[i].get();
                cpu_bytes += size;
            }
            load(*u);
#ifdef EDGE_NPU2
            if (device && npu->publish(*u)) npu_ok = true;
#endif
        }
        scratch_size = scratch;
        for (int i = 0; i < threads; ++i) workers.emplace_back([this] { work(); });
#ifdef EDGE_NPU2
        if (npu_ok) for (int i = 0; i < kCores; ++i) lanes.emplace_back([this, i] { lane(i); });
#endif
        count.load_ms = ms(born);
    }
    // Obligatorio en el destructor de cada modelo: los hilos usan sus datos y sus funciones.
    void stop() {
        { std::lock_guard l(sleep); quit = true; }
        wake.notify_all();
        for (auto &t : workers) t.join();
        for (auto &t : lanes) t.join();
        if (setting("EDGE_NPU_PROFILE", 0)) {
            std::fprintf(stderr, "EDGESTAGES hilo-ms:");
            for (int i = 0; i < kMaxStages; ++i) if (spent[i]) std::fprintf(stderr, " %s %.0f,", name(i), spent[i] / 1e6);
            std::fprintf(stderr, " productos CPU %.0f, columnas %.0f, espera %.0f\n", spent[kMaxStages] / 1e6, spent[kMaxStages + 1] / 1e6, idle_us / 1e3);
        }
        workers.clear();
        lanes.clear();
    }
    virtual ~Runner() = default;

public:
    Runner(const Runner &) = delete;
    Stats stats() const {
        Stats s = count;
        s.cpu_bytes = cpu_bytes;
#ifdef EDGE_NPU2
        if (npu) s.npu_bytes = npu->bytes;
#endif
        s.npu_ms = npu_us / 1e3;
        s.idle_ms = idle_us / 1e3;
        return s;
    }
};
} // namespace edge::qwen35
