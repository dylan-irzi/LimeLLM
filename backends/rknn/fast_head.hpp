// Matriz de salida en dos pasos para elección voraz.
//
// La matriz de salida (262144 x 1536, Q8_0, 408 MiB) se leía entera por cada lote de
// generación: una cuarta parte del tiempo. Aquí una copia de 80 MiB puntúa todo el
// vocabulario y solo los candidatos se recalculan con las filas Q8_0 originales y la
// misma cuantización que ggml. Los demás logits quedan en -inf: sirve para elegir el
// máximo, no para muestrear.
//
// La copia está en una base donde las dimensiones van de más a menos importantes para
// los estados reales: las primeras con 4 bits, luego 2 y el resto 1. Todas se leen como
// códigos de 4 bits con una tabla de 16 entradas por consulta (TBL suma 16 filas a la vez).
//
// Un candidato se descarta solo si su puntuación queda z desviaciones por debajo del
// mejor valor exacto. Si la lista se llena sin llegar a ese margen, se usa la matriz completa.
// tools/npu/make_head.py construye el archivo y benchmarks/npu/head_check.cpp mide z.
#pragma once
#include "attention.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace edge {
class FastHead {
public:
    // Archivo: cabecera, media F32 [width], base F32 [width][width], escalas F32 [tokens]
    // y códigos [tokens/32][nibbles][16], alineados a 64 bytes. Cada grupo de 16 bytes
    // lleva las filas 0-15 en los 4 bits bajos y las 16-31 en los altos.
    struct Header { char magic[8]; uint32_t version, tokens, width, bits4, bits2, bits1; uint64_t model_bytes, check; uint8_t pad[16]; };
    static_assert(sizeof(Header) == 64, "cabecera");
    static constexpr int kRows = 32;
    int keep = 1024;
    float z = 6;        // con 3 falla 1 de 3145 decisiones de prueba; desde 4, ninguna
    uint64_t passes = 0, fallbacks = 0, refined = 0;

    explicit FastHead(const std::string &file) {
        const int fd = open(file.c_str(), O_RDONLY | O_CLOEXEC);
        struct stat st{};
        if (fd < 0 || fstat(fd, &st) || size_t(st.st_size) < sizeof(Header)) {
            if (fd >= 0) close(fd);
            throw std::runtime_error("No se pudo leer " + file);
        }
        bytes = st.st_size;
        base = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0);
        close(fd);
        if (base == MAP_FAILED) throw std::runtime_error("No se pudo mapear " + file);
        std::memcpy(&head, base, sizeof head);
        nibbles = head.bits4 + head.bits2 / 2 + head.bits1 / 4;
        const bool sane = !std::memcmp(head.magic, "EDGEHEAD", 8) && head.version == 2 && head.width == 1536 && head.tokens &&
            head.tokens % kRows == 0 && head.tokens <= 1u << 20 && !(head.bits2 % 2) && !(head.bits1 % 4) &&
            uint64_t(head.bits4) + head.bits2 + head.bits1 == head.width && !(nibbles % 2);
        const uint64_t before = sizeof head + (uint64_t(head.width) + 1) * head.width * 4 + uint64_t(head.tokens) * 4;
        const uint64_t at = (before + 63) / 64 * 64;
        if (!sane || bytes != at + uint64_t(head.tokens) * nibbles / 2) {
            munmap(base, bytes);
            throw std::runtime_error("Cabeza rápida inválida: " + file);
        }
        const auto *p = static_cast<const uint8_t *>(base);
        mean = reinterpret_cast<const float *>(p + sizeof head);
        project = mean + head.width;
        scale = project + size_t(head.width) * head.width;
        codes = p + at;
    }
    ~FastHead() { munmap(base, bytes); }
    FastHead(const FastHead &) = delete;
    FastHead &operator=(const FastHead &) = delete;

    int tokens() const { return head.tokens; }
    int width() const { return head.width; }
    uint64_t model_bytes() const { return head.model_bytes; }
    // FNV-1a de unas filas repartidas por la matriz: detecta otro modelo del mismo tamaño.
    bool matches(const uint8_t *rows, size_t stride) const {
        uint64_t h = 1469598103934665603ull;
        for (uint32_t t = 0; t < head.tokens; t += head.tokens / 16)
            for (size_t i = 0; i < size_t(head.width) / 32 * 34; ++i) h = (h ^ rows[t * stride + i]) * 1099511628211ull;
        return h == head.check;
    }

    // Una consulta cada vez: puntuar es más caro que leer, así que juntarlas no ahorra.
    // Orden: begin (hilo 0), turn, tables (0), scan, merge (0), refine, con barreras en medio.
    void begin(const float *state, int nth) {
        x = state;
        turned.resize(head.width);
        fine.resize(head.width);
        fine_d.resize(head.width / 32);
        table.resize(size_t(nibbles) * 16);
        found.resize(nth);
    }
    // Todos los hilos: lleva el estado a la base de la copia.
    void turn(int ith, int nth) {
        const int from = int64_t(head.width) * ith / nth, to = int64_t(head.width) * (ith + 1) / nth;
        for (int d = from; d < to; ++d) turned[d] = dot(project + size_t(d) * head.width, x, head.width);
    }
    // Hilo 0: tablas de 7 bits por código.
    void tables() {
        std::vector<float> raw(size_t(nibbles) * 16), low(nibbles);
        const float *y = turned.data();
        float most = 0, all = 0, power = 0;
        bias = 0;
        for (int j = 0, d = 0; j < nibbles; ++j) {
            const int bits = d < int(head.bits4) ? 4 : d < int(head.bits4 + head.bits2) ? 2 : 1, each = 4 / bits;
            const float step = bits == 4 ? kStep4 : bits == 2 ? kStep2 : kStep1, half = float(1 << bits) / 2 - .5f;
            float *t = &raw[size_t(j) * 16], lo = 1e30f, hi = -1e30f;
            for (int c = 0; c < 16; ++c) {
                float v = 0;
                for (int e = 0; e < each; ++e) v += y[d + e] * (float((c >> (e * bits)) & ((1 << bits) - 1)) - half) * step;
                t[c] = v; lo = std::min(lo, v); hi = std::max(hi, v);
            }
            const float var = bits == 4 ? .0115f : bits == 2 ? .1188f : .3634f;     // error de una normal cuantizada
            for (int e = 0; e < each; ++e) power += y[d + e] * y[d + e] * var;
            d += each;
            low[j] = lo; bias += lo; most = std::max(most, hi - lo); all += hi - lo;
        }
        // La suma cabe en 16 bits y dos valores seguidos en 8.
        unit = std::max({most / 127, all / 65000, 1e-30f});
        for (int j = 0; j < nibbles; ++j) for (int c = 0; c < 16; ++c)
            table[size_t(j) * 16 + c] = uint8_t(std::min(127.f, std::nearbyint((raw[size_t(j) * 16 + c] - low[j]) / unit)));
        common = dot(mean, x, head.width);
        bias += z * std::sqrt(power + unit * unit * nibbles / 12);
        quantize(x, fine.data(), fine_d.data());
    }
    // Todos los hilos: puntúa un tramo de vocabulario. Guarda la cota superior, con el margen incluido.
    void scan(int ith, int nth) {
        const int groups = head.tokens / kRows;
        const int from = int64_t(groups) * ith / nth, to = int64_t(groups) * (ith + 1) / nth;
        auto &mine = found[ith];
        mine.clear();
        float limit = -std::numeric_limits<float>::infinity();
        alignas(16) float s[kRows];
        for (int g = from; g < to; ++g) {
            if (rows(g, s) <= limit) continue;
            for (int i = 0; i < kRows; ++i) if (s[i] > limit) mine.push_back({s[i], g * kRows + i});
            if (int(mine.size()) >= keep * 3) limit = trim(mine);
        }
        trim(mine);
    }
    // Hilo 0: une las listas y descarta lo que no puede ganar. Devuelve false si no hay garantía.
    bool merge(const uint8_t *weights, size_t stride) {
        ++passes;
        auto &all = chosen;
        all.clear();
        for (auto &f : found) all.insert(all.end(), f.begin(), f.end());
        trim(all);
        const int probe = std::min<int>(16, all.size());
        std::partial_sort(all.begin(), all.begin() + probe, all.end(), [](const Hit &a, const Hit &b) { return a.score > b.score; });
        best = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < probe; ++i) best = std::max(best, exact(weights, stride, all[i].id));
        const auto end = std::partition(all.begin(), all.end(), [&](const Hit &h) { return h.score >= best; });
        if (end == all.end() && int(all.size()) == keep) { ++fallbacks; return false; }
        // Los 16 primeros siempre: el mejor exacto puede quedar por debajo de su propia cota.
        all.erase(std::max(end, all.begin() + probe), all.end());
        refined += all.size();
        return true;
    }
    // Todos los hilos: valor exacto de los candidatos en una fila de logits.
    void refine(const uint8_t *weights, size_t stride, int ith, int nth, float *out) const {
        const int n = int(chosen.size()), from = n * ith / nth, to = n * (ith + 1) / nth;
        for (int i = from; i < to; ++i) out[chosen[i].id] = exact(weights, stride, chosen[i].id);
    }
    // Hilo 0, tras refine: el mejor candidato. En un empate, el de menor identificador.
    int32_t winner(const float *out) const {
        int32_t id = chosen.front().id;
        for (const auto &h : chosen) if (out[h.id] > out[id] || (out[h.id] == out[id] && h.id < id)) id = h.id;
        return id;
    }
    // Hilo 0, tras refine: true si el token propuesto pierde con claridad y las filas
    // siguientes del lote ya no se van a leer.
    bool rejects(int row, const float *out) const {
        if (row >= int(expect.size())) return false;
        float top = -std::numeric_limits<float>::infinity();
        for (const auto &h : chosen) top = std::max(top, out[h.id]);
        return out[expect[row]] < top - .05f;
    }
    // Propuesta del borrador para cada fila del lote. Vacío: hacen falta todas las filas.
    std::vector<int32_t> expect;

private:
    struct Hit { float score; int32_t id; };
    float trim(std::vector<Hit> &v) const {
        if (int(v.size()) <= keep) return -std::numeric_limits<float>::infinity();
        std::nth_element(v.begin(), v.begin() + keep - 1, v.end(), [](const Hit &a, const Hit &b) { return a.score > b.score; });
        v.resize(keep);
        return v.back().score;
    }
    static float dot(const float *a, const float *b, int n) {
#if defined(__aarch64__)
        float32x4_t s[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
        for (int i = 0; i < n; i += 16) for (int k = 0; k < 4; ++k) s[k] = vfmaq_f32(s[k], vld1q_f32(a + i + k * 4), vld1q_f32(b + i + k * 4));
        return vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3])));
#else
        float s = 0;
        for (int i = 0; i < n; ++i) s += a[i] * b[i];
        return s;
#endif
    }
    // 32 filas. Devuelve la mejor cota.
    float rows(int g, float *s) const {
        const uint8_t *c = codes + size_t(g) * nibbles * 16, *t = table.data();
        const float *w = scale + size_t(g) * kRows;
#if defined(__aarch64__)
        const auto mask = vdupq_n_u8(15);
        uint16x8_t a[4] = {vdupq_n_u16(0), vdupq_n_u16(0), vdupq_n_u16(0), vdupq_n_u16(0)};
        for (int j = 0; j < nibbles; j += 2, c += 32, t += 32) {
            const auto x = vld1q_u8(c), y = vld1q_u8(c + 16), u = vld1q_u8(t), v = vld1q_u8(t + 16);
            const auto lo = vaddq_u8(vqtbl1q_u8(u, vandq_u8(x, mask)), vqtbl1q_u8(v, vandq_u8(y, mask)));
            const auto hi = vaddq_u8(vqtbl1q_u8(u, vshrq_n_u8(x, 4)), vqtbl1q_u8(v, vshrq_n_u8(y, 4)));
            a[0] = vaddw_u8(a[0], vget_low_u8(lo)); a[1] = vaddw_high_u8(a[1], lo);
            a[2] = vaddw_u8(a[2], vget_low_u8(hi)); a[3] = vaddw_high_u8(a[3], hi);
        }
        // (suma * unidad + base) * escala de la fila + parte común
        const auto shift = vdupq_n_f32(bias), same = vdupq_n_f32(common);
        auto top = vdupq_n_f32(-std::numeric_limits<float>::infinity());
        for (int i = 0; i < 4; ++i) {
            const auto lo = vfmaq_f32(same, vfmaq_n_f32(shift, vcvtq_f32_u32(vmovl_u16(vget_low_u16(a[i]))), unit), vld1q_f32(w + i * 8));
            const auto hi = vfmaq_f32(same, vfmaq_n_f32(shift, vcvtq_f32_u32(vmovl_high_u16(a[i])), unit), vld1q_f32(w + i * 8 + 4));
            vst1q_f32(s + i * 8, lo);
            vst1q_f32(s + i * 8 + 4, hi);
            top = vmaxq_f32(top, vmaxq_f32(lo, hi));
        }
        return vmaxvq_f32(top);
#else
        float top = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < kRows; ++i) {
            uint32_t sum = 0;
            for (int j = 0; j < nibbles; ++j) sum += t[j * 16 + ((c[j * 16 + i % 16] >> (i / 16 * 4)) & 15)];
            s[i] = (sum * unit + bias) * w[i] + common;
            top = std::max(top, s[i]);
        }
        return top;
#endif
    }
    // Como quantize_row_q8_0 de ggml: escala guardada en FP16 y redondeo al más próximo.
    void quantize(const float *x, int8_t *to, float *d) const {
        for (uint32_t b = 0; b < head.width / 32; ++b, x += 32, to += 32) {
            const float step = npu::peak(x, 32) / 127, inv = step ? 1 / step : 0;
#if defined(__aarch64__)
            d[b] = float(float16_t(step));
#else
            d[b] = step;
#endif
            for (int e = 0; e < 32; ++e) to[e] = int8_t(std::nearbyint(x[e] * inv));
        }
    }
    float exact(const uint8_t *weights, size_t stride, int id) const {
        const auto *w = reinterpret_cast<const npu::Q8Block *>(weights + id * stride);
        const int8_t *x = fine.data();
        const float *d = fine_d.data();
        float s = 0;
        for (uint32_t b = 0; b < head.width / 32; ++b, x += 32) {
#if defined(__aarch64__)
            const auto z = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w[b].q), vld1q_s8(x)), vld1q_s8(w[b].q + 16), vld1q_s8(x + 16));
            s += float(vaddvq_s32(z)) * (npu::half_to_float(w[b].d) * d[b]);
#else
            int32_t z = 0;
            for (int e = 0; e < 32; ++e) z += int(w[b].q[e]) * x[e];
            s += z * (npu::half_to_float(w[b].d) * d[b]);
#endif
        }
        return s;
    }

    static constexpr float kStep4 = .3352f, kStep2 = .9957f, kStep1 = 1.596f;   // cuantización óptima de una normal
    Header head{};
    void *base = nullptr;
    size_t bytes = 0;
    int nibbles = 0;
    const float *mean = nullptr, *project = nullptr, *scale = nullptr;
    const uint8_t *codes = nullptr;
    // Trabajo compartido entre hilos.
    const float *x = nullptr;
    float unit = 1, bias = 0, common = 0, best = 0;
    std::vector<float> turned, fine_d;
    std::vector<int8_t> fine;
    std::vector<uint8_t> table;
    std::vector<std::vector<Hit>> found;    // por hilo
    std::vector<Hit> chosen;
};
} // namespace edge
