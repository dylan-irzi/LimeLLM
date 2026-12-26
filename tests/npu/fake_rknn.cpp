// Doble de prueba de librknnrt para PC. NO es aceleración: calcula en la CPU el
// producto INT8 exacto con los diseños nativos documentados para RK3588.
// FAKE_RKNN_FAIL=N hace fallar el envío N. FAKE_RKNN_CORRUPT=N altera su salida.
// FAKE_RKNN_ROWS=M solo cuenta los productos de M filas o más: con 1024, los de la atención global de Gemma 4.
// Sirve para validar precisión y conversiones sin placa. Nunca se instala.
#include "rknn_matmul_api.h"
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
namespace {
struct Ctx { rknn_matmul_info i; rknn_tensor_mem *m[3]{}; };
std::map<int, std::pair<void *, int>> buffers;   // fd -> puntero, referencias
int next_fd = 100;
Ctx *get(rknn_matmul_ctx c) { return reinterpret_cast<Ctx *>(uintptr_t(c)); }
int dot(const int8_t *a, const int8_t *b, int k) {   // b avanza 1024 cada 32
    int s = 0;
    for (int i = 0; i < k; i += 32, a += 32, b += 1024) {
#if defined(__AVX2__)
        auto x = _mm256_loadu_si256((const __m256i *)a), y = _mm256_loadu_si256((const __m256i *)b);
        auto t = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(x), _mm256_sign_epi8(y, x)), _mm256_set1_epi16(1));
        auto h = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
        h = _mm_hadd_epi32(h, h); s += _mm_cvtsi128_si32(_mm_hadd_epi32(h, h));
#else
        for (int j = 0; j < 32; ++j) s += int(a[j]) * b[j];
#endif
    }
    return s;
}
}
extern "C" {
int rknn_matmul_create(rknn_matmul_ctx *c, rknn_matmul_info *i, rknn_matmul_io_attr *io) {
    if (i->type != RKNN_INT8_MM_INT8_TO_INT32 || !i->B_layout || !i->AC_layout || i->K % 32 || i->N % 32 || i->K > 8192) return -1;
    std::memset(io, 0, sizeof *io);
    auto set = [](rknn_matmul_tensor_attr &a, std::vector<int> d, int width, rknn_tensor_type t) {
        a.n_dims = d.size(); a.size = width; a.type = t;
        for (size_t j = 0; j < d.size(); ++j) { a.dims[j] = d[j]; a.size *= d[j]; }
    };
    set(io->A, {i->K / 16, i->M, 16}, 1, RKNN_TENSOR_INT8);
    set(io->B, {i->N / 32, i->K / 32, 32, 32}, 1, RKNN_TENSOR_INT8);
    set(io->C, {i->N / 4, i->M, 4}, 4, RKNN_TENSOR_INT32);
    *c = uintptr_t(new Ctx{*i, {}});
    return 0;
}
int rknn_matmul_destroy(rknn_matmul_ctx c) { delete get(c); return 0; }
int rknn_matmul_set_core_mask(rknn_matmul_ctx, rknn_core_mask) { return 0; }
rknn_tensor_mem *rknn_create_mem2(rknn_context, uint64_t size, uint64_t) {
    auto *m = new rknn_tensor_mem{};
    m->virt_addr = std::aligned_alloc(4096, (size + 4095) / 4096 * 4096);
    m->size = size; m->fd = next_fd++;
    buffers[m->fd] = {m->virt_addr, 1};
    return m;
}
rknn_tensor_mem *rknn_create_mem_from_fd(rknn_context, int32_t fd, void *v, uint32_t size, int32_t off) {
    if (!buffers.count(fd)) return nullptr;
    ++buffers[fd].second;
    auto *m = new rknn_tensor_mem{};
    m->virt_addr = v; m->fd = fd; m->size = size; m->offset = off;
    return m;
}
int rknn_destroy_mem(rknn_context, rknn_tensor_mem *m) {
    auto &b = buffers[m->fd];
    if (!--b.second) { std::free(b.first); buffers.erase(m->fd); }
    delete m;
    return 0;
}
int rknn_mem_sync(rknn_context, rknn_tensor_mem *, rknn_mem_sync_mode) { return 0; }
int rknn_matmul_set_io_mem(rknn_matmul_ctx c, rknn_tensor_mem *m, rknn_matmul_tensor_attr *a) {
    get(c)->m[a->n_dims == 4 ? 1 : a->type == RKNN_TENSOR_INT8 ? 0 : 2] = m;
    return 0;
}
int rknn_matmul_run(rknn_matmul_ctx h) {
    static std::atomic<int> calls{0};
    const char *rows = std::getenv("FAKE_RKNN_ROWS");
    const int call = rows && get(h)->i.M < std::atoi(rows) ? 0 : ++calls;
    auto is = [&](const char *n) { const char *v = std::getenv(n); return v && call && std::atoi(v) == call; };
    if (is("FAKE_RKNN_FAIL")) return -1;
    auto &c = *get(h);
    if (!c.m[0] || !c.m[1] || !c.m[2]) return -1;
    const int M = c.i.M, K = c.i.K, N = c.i.N;
    const auto *a = static_cast<int8_t *>(c.m[0]->virt_addr) + c.m[0]->offset, *b = static_cast<int8_t *>(c.m[1]->virt_addr) + c.m[1]->offset;
    auto *y = reinterpret_cast<int32_t *>(static_cast<int8_t *>(c.m[2]->virt_addr) + c.m[2]->offset);
    std::vector<int8_t> x(size_t(M) * K);
    for (int m = 0; m < M; ++m) for (int k = 0; k < K; k += 16) std::memcpy(&x[size_t(m) * K + k], a + size_t(k) * M + m * 16, 16);
    for (int n = 0; n < N; ++n) for (int m = 0; m < M; ++m)
        y[size_t(n / 4) * M * 4 + m * 4 + n % 4] = dot(&x[size_t(m) * K], b + size_t(n / 32) * 32 * K + n % 32 * 32, K);
    if (is("FAKE_RKNN_CORRUPT")) for (int i = 0; i < M * N; ++i) y[i] += 1;
    return 0;
}
}
