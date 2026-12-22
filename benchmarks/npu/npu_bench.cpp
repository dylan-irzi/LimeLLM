// Banco de pruebas RKNN MatMul independiente del motor. Una línea JSON por caso.
//   npu_bench caps                         combinaciones admitidas y exactitud
//   npu_bench sweep [--types int8,fp16,int4] [--shapes 1536x6144,...] [--m 1,2,...]
//        [--cores 3] [--layout native|norm] [--mem cache|nocache] [--sync auto|manual]
//        [--reps 30] [--warm 300] [--submit big|little] [--max-c 75]
//   npu_bench mem                          ancho de banda CPU sobre buffers RKNN
// Datos sintéticos enteros con resultado conocido. No usa pesos del modelo.
#include "kernels.hpp"
#include "rknn_matmul_api.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sched.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace edge::npu;
using Clock = std::chrono::steady_clock;
static double us(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}
static void need(bool ok, const std::string &w) { if (!ok) throw std::runtime_error(w); }

struct Kind { const char *name; rknn_matmul_type type; char a, b; int kalign, nalign; };
static const Kind kinds[] = {
    {"fp16_fp16_fp32", RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT32, 'f', 'f', 32, 16},
    {"fp16_fp16_fp16", RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT16, 'f', 'f', 32, 16},
    {"int8_int8_int32", RKNN_INT8_MM_INT8_TO_INT32, '8', '8', 32, 32},
    {"int8_int8_int8", RKNN_INT8_MM_INT8_TO_INT8, '8', '8', 32, 32},
    {"int8_int8_fp32", RKNN_INT8_MM_INT8_TO_FLOAT32, '8', '8', 32, 32},
    {"fp16_int8_fp32", RKNN_FLOAT16_MM_INT8_TO_FLOAT32, 'f', '8', 32, 32},
    {"fp16_int8_fp16", RKNN_FLOAT16_MM_INT8_TO_FLOAT16, 'f', '8', 32, 32},
    {"fp16_int4_fp32", RKNN_FLOAT16_MM_INT4_TO_FLOAT32, 'f', '4', 32, 64},
    {"fp16_int4_fp16", RKNN_FLOAT16_MM_INT4_TO_FLOAT16, 'f', '4', 32, 64},
    {"fp16_int4_bf16", RKNN_FLOAT16_MM_INT4_TO_BFLOAT16, 'f', '4', 32, 64},
    {"int4_int4_int16", RKNN_INT4_MM_INT4_TO_INT16, '4', '4', 32, 64},
    {"int8_int4_int32", RKNN_INT8_MM_INT4_TO_INT32, '8', '4', 32, 64},
    {"int8_int4_fp16", RKNN_INT8_MM_INT4_TO_FLOAT16, '8', '4', 32, 64},
};

static uint16_t to_half(float f) {
#if defined(__aarch64__)
    return vget_lane_u16(vreinterpret_u16_f16(vcvt_f16_f32(vdupq_n_f32(f))), 0);
#else
    (void)f; return 0;
#endif
}
static void put(void *p, char t, size_t i, int v) {
    if (t == 'f') static_cast<uint16_t *>(p)[i] = to_half(float(v));
    else if (t == '8') static_cast<int8_t *>(p)[i] = int8_t(v);
    else {
        auto &b = static_cast<uint8_t *>(p)[i / 2];
        b = i & 1 ? (b & 0x0f) | uint8_t(v << 4) : (b & 0xf0) | (v & 15);
    }
}
static double get(const void *p, rknn_tensor_type t, size_t i) {
    switch (t) {
    case RKNN_TENSOR_FLOAT32: return static_cast<const float *>(p)[i];
    case RKNN_TENSOR_FLOAT16: return half_to_float(static_cast<const uint16_t *>(p)[i]);
    case RKNN_TENSOR_INT32: return static_cast<const int32_t *>(p)[i];
    case RKNN_TENSOR_INT16: return static_cast<const int16_t *>(p)[i];
    case RKNN_TENSOR_INT8: return static_cast<const int8_t *>(p)[i];
    default: return NAN;
    }
}

struct Mat {
    rknn_matmul_ctx ctx{};
    rknn_matmul_info info{};
    rknn_matmul_io_attr io{};
    rknn_tensor_mem *a{}, *b{}, *c{};
    bool made = false;
    double t_create = 0, t_alloc = 0, t_bind = 0;
    ~Mat() {
        for (auto *m : {a, b, c}) if (m) rknn_destroy_mem(ctx, m);
        if (made) rknn_matmul_destroy(ctx);
    }
    int create(rknn_matmul_type t, int M, int K, int N, int mask, bool native, bool bnative = true) {
        info.M = M; info.K = K; info.N = N; info.type = t;
        info.B_layout = bnative; info.AC_layout = native;
        auto t0 = Clock::now();
        int rc = rknn_matmul_create(&ctx, &info, &io);
        if (rc) return rc;
        made = true;
        rc = rknn_matmul_set_core_mask(ctx, rknn_core_mask(mask));
        t_create = us(t0, Clock::now());
        return rc;
    }
    // shared: A del primer contexto importado por descriptor DMA-BUF.
    bool alloc(uint64_t flags, const Mat *shared = nullptr) {
        auto t0 = Clock::now();
        a = shared ? rknn_create_mem_from_fd(ctx, shared->a->fd, shared->a->virt_addr, io.A.size, 0)
                   : rknn_create_mem2(ctx, io.A.size, flags);
        b = rknn_create_mem2(ctx, io.B.size, flags);
        c = rknn_create_mem2(ctx, io.C.size, flags);
        t_alloc = us(t0, Clock::now());
        return a && b && c && a->virt_addr && b->virt_addr && c->virt_addr;
    }
    int bind() {
        auto t0 = Clock::now();
        int rc = rknn_matmul_set_io_mem(ctx, a, &io.A);
        if (!rc) rc = rknn_matmul_set_io_mem(ctx, b, &io.B);
        if (!rc) rc = rknn_matmul_set_io_mem(ctx, c, &io.C);
        t_bind = us(t0, Clock::now());
        return rc;
    }
};

static double heat() {
    double t = 0;
    for (int i = 0; i < 12; ++i) {
        double v = 0;
        if (std::ifstream("/sys/class/thermal/thermal_zone" + std::to_string(i) + "/temp") >> v)
            t = std::max(t, v / 1000);
    }
    return t;
}
static long npu_hz() {
    long f = 0;
    std::ifstream("/sys/class/devfreq/fdab0000.npu/cur_freq") >> f;
    return f;
}
static void pin(int cpu) {
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s);
    sched_setaffinity(0, sizeof s, &s);
}

// Grupo fijo de hilos con espera pasiva. El hilo 0 es el que llama.
class Pool {
    std::vector<std::thread> t;
    std::mutex m;
    std::condition_variable go, done;
    std::function<void(int)> job;
    int epoch = 0, left = 0;
    bool stop = false;
public:
    Pool(int n, int first) {
        for (int i = 1; i < n; ++i) t.emplace_back([this, i, first] {
            pin(first + i);
            for (int seen = 0;;) {
                std::unique_lock<std::mutex> l(m);
                go.wait(l, [&] { return stop || epoch != seen; });
                if (stop) return;
                seen = epoch;
                l.unlock();
                job(i);
                l.lock();
                if (!--left) done.notify_one();
            }
        });
    }
    ~Pool() {
        { std::lock_guard<std::mutex> l(m); stop = true; }
        go.notify_all();
        for (auto &x : t) x.join();
    }
    void run(std::function<void(int)> f) {
        { std::lock_guard<std::mutex> l(m); job = f; left = int(t.size()); ++epoch; }
        go.notify_all();
        f(0);
        std::unique_lock<std::mutex> l(m);
        done.wait(l, [&] { return !left; });
    }
    int size() const { return int(t.size()) + 1; }
};

struct Stat {
    std::vector<double> v;
    std::string json() const {
        if (v.empty()) return "null";
        auto s = v;
        std::sort(s.begin(), s.end());
        double mean = 0, var = 0;
        for (double x : s) mean += x / s.size();
        for (double x : s) var += (x - mean) * (x - mean) / s.size();
        char b[160];
        std::snprintf(b, sizeof b, "{\"p50\":%.1f,\"p95\":%.1f,\"min\":%.1f,\"sd\":%.1f}",
                      s[s.size() / 2], s[std::min(s.size() - 1, size_t(s.size() * .95))], s[0], std::sqrt(var));
        return b;
    }
};

static int caps() {
    const int M = 32, K = 256, N = 256;
    std::mt19937 rng(7);
    std::vector<int> A(M * K), B(K * N);
    for (auto &x : A) x = int(rng() % 15) - 7;
    for (auto &x : B) x = int(rng() % 15) - 7;
    for (const auto &k : kinds) for (int mask : {1, 2, 4, 3, 7}) {
        if (mask != 1 && k.type != RKNN_INT8_MM_INT8_TO_INT32 && k.type != RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT16) continue;
        // El runtime 2.3.2 llama a abort() con algunos tipos. Un proceso por caso.
        std::fflush(stdout);
        const pid_t child = fork();
        if (child) {
            int st = 0;
            waitpid(child, &st, 0);
            if (!WIFEXITED(st)) std::printf("{\"test\":\"caps\",\"type\":\"%s\",\"mask\":%d,\"crash_signal\":%d}\n", k.name, mask, WTERMSIG(st));
            continue;
        }
        {
        Mat m;
        int create = m.create(k.type, M, K, N, mask, false, false), bind = -99, run = -99;
        double err = NAN, corr = NAN;
        if (!create && m.alloc(RKNN_FLAG_MEMORY_CACHEABLE)) {
            for (size_t i = 0; i < A.size(); ++i) put(m.a->virt_addr, k.a, i, A[i]);
            for (size_t i = 0; i < B.size(); ++i) put(m.b->virt_addr, k.b, i, B[i]);
            std::memset(m.c->virt_addr, 0x55, m.io.C.size);
            for (auto *x : {m.a, m.b, m.c}) rknn_mem_sync(m.ctx, x, RKNN_MEMORY_SYNC_TO_DEVICE);
            bind = m.bind();
            if (!bind) run = rknn_matmul_run(m.ctx);
            if (!run) {
                rknn_mem_sync(m.ctx, m.c, RKNN_MEMORY_SYNC_FROM_DEVICE);
                double d = 0, xx = 0, yy = 0, xy = 0;
                for (int i = 0; i < M; ++i) for (int j = 0; j < N; ++j) {
                    double x = 0;
                    for (int q = 0; q < K; ++q) x += A[i * K + q] * B[q * N + j];
                    const double y = get(m.c->virt_addr, m.io.C.type, i * N + j);
                    d += (x - y) * (x - y); xx += x * x; yy += y * y; xy += x * y;
                }
                err = std::sqrt(d / xx); corr = xy / std::sqrt(xx * std::max(yy, 1e-30));
            }
        }
        auto num = [](double v) { return std::isfinite(v) ? std::to_string(v) : std::string("null"); };
        std::printf("{\"test\":\"caps\",\"type\":\"%s\",\"mask\":%d,\"create\":%d,\"bind\":%d,\"run\":%d,"
                    "\"rel_l2\":%s,\"corr\":%s}\n", k.name, mask, create, bind, run,
                    num(err).c_str(), num(corr).c_str());
        std::fflush(stdout);
        }
        _exit(0);
    }
    return 0;
}

// Q4_0 aleatorio con la misma disposición de disco que ggml.
static std::vector<uint8_t> fake_q4(int K, int N, std::mt19937 &rng) {
    std::vector<uint8_t> w(size_t(K / 32) * kQ4Block * N);
    for (size_t i = 0; i < w.size(); i += kQ4Block) {
        const uint16_t d = to_half(0.01f + (rng() % 100) * 1e-4f);
        std::memcpy(&w[i], &d, 2);
        for (int j = 2; j < kQ4Block; ++j) w[i + j] = uint8_t(rng());
    }
    return w;
}

struct Opt {
    std::string types = "int8,fp16,int4", shapes = "1536x6144,1536x12288,6144x1536,12288x1536,1536x2048,2048x1536,1536x4096,4096x1536",
                ms = "1,2,4,8,16,32,64,128,256,512", layout = "native", mem = "cache", sync = "auto", submit = "big", split = "n";
    int cores = 3, reps = 30, share = 1, warm = 300;
    double maxc = 75;
};
static std::vector<std::string> parts(const std::string &s, char c = ',') {
    std::vector<std::string> r; std::stringstream f(s); std::string x;
    while (std::getline(f, x, c)) r.push_back(x);
    return r;
}

// Mide el camino completo F32 -> A nativo -> NPU -> F32 con división por columnas
// (split n) o por la dimensión K con suma en CPU (split k).
static void sweep_case(const Opt &o, const std::string &type, int M, int K, int N, Pool &cpu, Pool &sub) {
    const bool i8 = type == "int8", i4 = type == "int4";
    const auto kind = i8 ? RKNN_INT8_MM_INT8_TO_INT32 : i4 ? RKNN_INT4_MM_INT4_TO_INT16 : RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT16;
    const bool native = o.layout == "native";
    bool byk = o.split == "k" || K > 8192;
    const int al = byk ? 32 : i4 ? 64 : 32, len = byk ? K : N;
    std::vector<int> at{0};
    for (int i = 1; i <= o.cores; ++i) at.push_back(i == o.cores ? len : (len * i / o.cores + al / 2) / al * al);
    std::vector<std::unique_ptr<Mat>> mats;
    double create = 0, alloc = 0, bind = 0;
    uint64_t bytes = 0;
    const bool share = o.share && !byk && o.cores > 1;
    for (int i = 0; i < o.cores; ++i) {
        auto m = std::make_unique<Mat>();
        const int part = at[i + 1] - at[i];
        need(!m->create(kind, M, byk ? part : K, byk ? N : part, 1 << i, native), "create " + type);
        need(m->alloc(o.mem == "cache" ? RKNN_FLAG_MEMORY_CACHEABLE : RKNN_FLAG_MEMORY_NON_CACHEABLE,
                      share && i ? mats[0].get() : nullptr), "alloc");
        create += m->t_create; alloc += m->t_alloc;
        bytes += m->io.B.size + m->io.C.size + (share && i ? 0 : m->io.A.size);
        mats.push_back(std::move(m));
    }
    std::mt19937 rng(11);
    std::vector<float> x(size_t(M) * K), y(size_t(M) * N), sa(M), sb(N);
    std::normal_distribution<float> g;
    for (auto &v : x) v = g(rng);
    // Pesos: ruta real Q4_0 -> INT8 nativo. Para FP16/INT4 se rellena con ruido.
    double scales = 0, pack = 0;
    std::vector<uint8_t> w;
    if (i8) {
        w = fake_q4(K, N, rng);
        const size_t rb = size_t(K / 32) * kQ4Block;
        auto t0 = Clock::now();
        std::atomic<int> next{0};
        cpu.run([&](int) { for (int n; (n = next.fetch_add(32)) < N;)
            for (int j = n; j < n + 32; ++j) sb[j] = q4_row_scale(&w[j * rb], K); });
        auto t1 = Clock::now();
        for (int i = 0; i < o.cores; ++i) {
            next = byk ? 0 : at[i];
            const int end = byk ? N : at[i + 1], base = byk ? 0 : at[i];
            const int k0 = byk ? at[i] : 0, kn = byk ? at[i + 1] - at[i] : K;
            cpu.run([&](int) { for (int n; (n = next.fetch_add(32)) < end;)
                pack_q4_group(&w[n * rb], rb, k0, kn, &sb[n],
                              static_cast<int8_t *>(mats[i]->b->virt_addr) + size_t(n - base) * kn); });
        }
        scales = us(t0, t1); pack = us(t1, Clock::now());
    } else for (auto &m : mats) {
        auto *p = static_cast<uint8_t *>(m->b->virt_addr);
        if (!i8 && !i4) for (size_t i = 0; i < m->io.B.size / 2; ++i)
            reinterpret_cast<uint16_t *>(p)[i] = to_half(((rng() & 255) - 128) * 1e-3f);
        else for (size_t i = 0; i < m->io.B.size; ++i) p[i] = uint8_t(rng());
    }
    const bool manual = o.sync == "manual";
    for (auto &m : mats) {
        rknn_mem_sync(m->ctx, m->b, RKNN_MEMORY_SYNC_TO_DEVICE);
        need(!m->bind(), "bind"); bind += m->t_bind;
    }
    Stat qa, sync, run, dq, total, slow;
    double cold = 0;
    int ok = 0;
    const auto begin = Clock::now();
    for (int rep = -1; rep < o.reps;) {
        // Tras la primera (fría) se descartan ejecuciones durante warm ms: los
        // gobernadores ondemand tardan en subir NPU y DRAM desde 300/528 MHz.
        auto t0 = Clock::now();
        cpu.run([&](int t) {
            const int T = cpu.size(), m0 = (M * t / T + 3) / 4 * 4, m1 = t + 1 == T ? M : std::min(M, (M * (t + 1) / T + 3) / 4 * 4);
            if (m0 >= m1) return;
            if (i8) scale_a(x.data(), K, m0, m1, K, sa.data());
            for (int i = 0; i < (byk ? o.cores : share ? 1 : o.cores); ++i) {
                auto *a = mats[i]->a->virt_addr;
                const int k0 = byk ? at[i] : 0, kn = byk ? at[i + 1] - at[i] : K;
                if (i8) quant_a(&x[k0], K, m0, m1, native ? Layout{size_t(M), kA} : Layout{1, size_t(kn)}, kn, static_cast<int8_t *>(a), sa.data());
#if defined(__aarch64__)
                else if (!i8 && !i4) for (int m = m0; m < m1; ++m) for (int k = 0; k < kn; k += 8) {
                    const float *s = &x[size_t(m) * K + k0 + k];
                    vst1q_f16(static_cast<float16_t *>(a) + (native ? size_t(k) * M + m * 8 : size_t(m) * kn + k),
                              vcvt_high_f16_f32(vcvt_f16_f32(vld1q_f32(s)), vld1q_f32(s + 4)));
                }
#endif
                else if (!cold && t == 0) for (size_t j = 0; j < mats[i]->io.A.size; ++j) static_cast<int8_t *>(a)[j] = int8_t(j * 37);
            }
        });
        auto t1 = Clock::now();
        if (manual) for (int i = 0; i < (share ? 1 : o.cores); ++i) rknn_mem_sync(mats[i]->ctx, mats[i]->a, RKNN_MEMORY_SYNC_TO_DEVICE);
        auto t2 = Clock::now();
        std::atomic<int> bad{0};
        double each[3]{};
        sub.run([&](int i) {
            if (i >= o.cores) return;
            auto s = Clock::now();
            if (rknn_matmul_run(mats[i]->ctx)) ++bad;
            each[i] = us(s, Clock::now());
        });
        need(!bad, "run");
        auto t3 = Clock::now();
        if (manual) for (auto &m : mats) rknn_mem_sync(m->ctx, m->c, RKNN_MEMORY_SYNC_FROM_DEVICE);
        auto t4 = Clock::now();
        cpu.run([&](int t) {
            const int T = cpu.size(), m0 = (M * t / T + 3) / 4 * 4, m1 = t + 1 == T ? M : std::min(M, (M * (t + 1) / T + 3) / 4 * 4);
            if (m0 >= m1) return;
            for (int i = 0; i < o.cores; ++i) {
                const void *c = mats[i]->c->virt_addr;
                const int n0 = byk ? 0 : at[i], nn = byk ? N : at[i + 1] - at[i];
                if (i8) dequant_c(static_cast<const int32_t *>(c), m0, m1, native ? Layout{size_t(M), kC} : Layout{1, size_t(nn)}, nn, sa.data(), &sb[n0], &y[n0], N, byk && i);
#if defined(__aarch64__)
                else if (!i8 && !i4) for (int m = m0; m < m1; ++m) for (int n = 0; n < nn; n += 8) {
                    // C nativo FP16 en RK3588: [N/8][M][8]
                    const auto h = vld1q_f16(static_cast<const float16_t *>(c) + (native ? size_t(n) * M + m * 8 : size_t(m) * nn + n));
                    float *d = &y[size_t(m) * N + n0 + n];
                    auto lo = vcvt_f32_f16(vget_low_f16(h)), hi = vcvt_high_f32_f16(h);
                    if (byk && i) { lo = vaddq_f32(lo, vld1q_f32(d)); hi = vaddq_f32(hi, vld1q_f32(d + 4)); }
                    vst1q_f32(d, lo); vst1q_f32(d + 4, hi);
                }
#endif
            }
        });
        auto t5 = Clock::now();
        if (rep < 0) {
            if (!cold) cold = us(t0, t5);
            if (us(begin, t5) >= o.warm * 1e3) rep = 0;
            continue;
        }
        ++rep;
        qa.v.push_back(us(t0, t1)); sync.v.push_back(us(t1, t2) + us(t3, t4)); run.v.push_back(us(t2, t3));
        dq.v.push_back(us(t4, t5)); total.v.push_back(us(t0, t5));
        slow.v.push_back(*std::max_element(each, each + o.cores));
        ++ok;
    }
    // Error frente al producto F32 exacto con los pesos Q4_0 originales.
    double err = NAN;
    if (i8) {
        double d = 0, s = 0;
        const size_t rb = size_t(K / 32) * kQ4Block;
        for (int t = 0; t < 400; ++t) {
            const int m = rng() % M, n = rng() % N;
            double e = 0;
            for (int k = 0; k < K; ++k) {
                const uint8_t *b = &w[n * rb + (k / 32) * kQ4Block];
                uint16_t h; std::memcpy(&h, b, 2);
                const int j = k % 32, q = (j < 16 ? b[2 + j] & 15 : b[2 + j - 16] >> 4) - 8;
                e += double(half_to_float(h)) * q * x[size_t(m) * K + k];
            }
            d += (e - y[size_t(m) * N + n]) * (e - y[size_t(m) * N + n]); s += e * e;
        }
        err = std::sqrt(d / s);
    }
    rusage u{}; getrusage(RUSAGE_SELF, &u);
    auto med = [](Stat s) { std::sort(s.v.begin(), s.v.end()); return s.v[s.v.size() / 2]; };
    const double mac = double(M) * K * N;
    std::printf("{\"test\":\"sweep\",\"type\":\"%s\",\"M\":%d,\"K\":%d,\"N\":%d,\"cores\":%d,\"split\":\"%s\",\"layout\":\"%s\","
        "\"mem\":\"%s\",\"sync\":\"%s\",\"submit\":\"%s\",\"shared_a\":%d,\"create_us\":%.0f,\"alloc_us\":%.0f,\"bind_us\":%.0f,"
        "\"scale_us\":%.0f,\"pack_us\":%.0f,\"cold_us\":%.0f,\"quant_a\":%s,\"sync_us\":%s,\"npu\":%s,\"npu_slowest\":%s,\"dequant_c\":%s,\"total\":%s,"
        "\"npu_gmacs\":%.1f,\"e2e_gmacs\":%.1f,\"npu_gbs\":%.2f,\"rel_l2\":%s,\"rkmem_bytes\":%llu,\"rss_kib\":%ld,\"npu_hz\":%ld,\"temp_c\":%.1f,\"reps\":%d}\n",
        type.c_str(), M, K, N, o.cores, byk ? "k" : "n", o.layout.c_str(), o.mem.c_str(), o.sync.c_str(), o.submit.c_str(), share,
        create, alloc, bind, scales, pack, cold, qa.json().c_str(), sync.json().c_str(), run.json().c_str(), slow.json().c_str(), dq.json().c_str(), total.json().c_str(),
        mac / med(run) / 1e3, mac / med(total) / 1e3, bytes / med(run) / 1e3, std::isfinite(err) ? std::to_string(err).c_str() : "null",
        (unsigned long long)bytes, u.ru_maxrss, npu_hz(), heat(), ok);
    std::fflush(stdout);
}

static int memory() {
    Mat m;
    need(!m.create(RKNN_INT8_MM_INT8_TO_INT32, 128, 1536, 4096, 1, true), "create");
    const size_t size = 32 << 20;
    std::vector<char> host(size, 1);
    pin(4);
    for (auto [name, flag] : {std::pair<const char *, uint64_t>{"cache", RKNN_FLAG_MEMORY_CACHEABLE}, {"nocache", RKNN_FLAG_MEMORY_NON_CACHEABLE}}) {
        auto *b = rknn_create_mem2(m.ctx, size, flag);
        need(b && b->virt_addr, "alloc");
        Stat w, r, to, from;
        for (int i = 0; i < 15; ++i) {
            auto t0 = Clock::now(); std::memcpy(b->virt_addr, host.data(), size);
            auto t1 = Clock::now(); rknn_mem_sync(m.ctx, b, RKNN_MEMORY_SYNC_TO_DEVICE);
            auto t2 = Clock::now(); rknn_mem_sync(m.ctx, b, RKNN_MEMORY_SYNC_FROM_DEVICE);
            auto t3 = Clock::now(); std::memcpy(host.data(), b->virt_addr, size);
            auto t4 = Clock::now();
            w.v.push_back(us(t0, t1)); to.v.push_back(us(t1, t2)); from.v.push_back(us(t2, t3)); r.v.push_back(us(t3, t4));
        }
        std::printf("{\"test\":\"mem\",\"mem\":\"%s\",\"bytes\":%zu,\"write_us\":%s,\"sync_to\":%s,\"sync_from\":%s,\"read_us\":%s}\n",
                    name, size, w.json().c_str(), to.json().c_str(), from.json().c_str(), r.json().c_str());
        rknn_destroy_mem(m.ctx, b);
    }
    return 0;
}

int main(int argc, char **argv) try {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "caps") return caps();
    if (mode == "mem") return memory();
    need(mode == "sweep", "uso: npu_bench caps|mem|sweep [opciones]");
    Opt o;
    std::map<std::string, std::string *> text{{"--types", &o.types}, {"--shapes", &o.shapes}, {"--m", &o.ms}, {"--layout", &o.layout},
        {"--mem", &o.mem}, {"--sync", &o.sync}, {"--submit", &o.submit}, {"--split", &o.split}};
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string k = argv[i];
        if (text.count(k)) *text[k] = argv[i + 1];
        else if (k == "--cores") o.cores = std::atoi(argv[i + 1]);
        else if (k == "--warm") o.warm = std::atoi(argv[i + 1]);
        else if (k == "--reps") o.reps = std::atoi(argv[i + 1]);
        else if (k == "--share-a") o.share = std::atoi(argv[i + 1]);
        else if (k == "--max-c") o.maxc = std::atof(argv[i + 1]);
        else need(false, "opción desconocida " + k);
    }
    need(o.cores >= 1 && o.cores <= 3 && o.reps > 0, "cores 1..3, reps > 0");
    pin(4);
    Pool cpu(4, 4), sub(3, o.submit == "little" ? 0 : 4);
    for (auto &t : parts(o.types)) for (auto &s : parts(o.shapes)) for (auto &ms : parts(o.ms)) {
        const auto d = parts(s, 'x');
        while (heat() > o.maxc) sleep(2);
        try { sweep_case(o, t, std::stoi(ms), std::stoi(d.at(0)), std::stoi(d.at(1)), cpu, sub); }
        catch (const std::exception &e) {
            std::printf("{\"test\":\"sweep\",\"type\":\"%s\",\"M\":%s,\"shape\":\"%s\",\"error\":\"%s\"}\n", t.c_str(), ms.c_str(), s.c_str(), e.what());
        }
    }
} catch (const std::exception &e) { std::fprintf(stderr, "npu_bench: %s\n", e.what()); return 1; }
