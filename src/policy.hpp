#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace edge {
enum class KV { f16, q8, q4 };

struct Options {
#ifdef EDGE_NPU2
    std::string backend="auto";
#else
    std::string backend="cpu";
#endif
    int npu_mib=1024;    // con 128 el prefill de 8192 tokens tarda 52 s en vez de 29
    std::string model, prompt, needle;
    std::string question;       // pregunta sobre --file o --needle
    std::string cache;          // KV del documento en disco
    std::string request;        // petición JSON para SenseNova-Decision, o "-" para una por línea
    std::string mmproj;         // codificador de imágenes, o vacío
    std::vector<std::string> images;                // archivos que lee Gemma antes del texto
    std::string motor="llama";  // texto de Gemma: llama (por defecto) o propio (src/gemma4)
    std::string draft="auto";   // borrador para generación especulativa: ruta, auto u off
    std::string head="auto";    // cabeza rápida: ruta, auto u off
    int draft_max = 3;          // 3 y el token pendiente llenan el núcleo de 4 filas
    int ctx = 8192, block = 128, threads = 4, limit = 64, reserve_mib = 1024;
    int image_tokens = 0;       // máximo por imagen, o 0 para el habitual de cada modelo
    int depth = -1;
    bool big = false;
    bool disk = false;          // pesos en disco, capa a capa
    KV kv = KV::q8;
};

constexpr uint64_t MiB = 1ULL << 20;
constexpr uint64_t pad256(uint64_t n) { return (n + 255) / 256 * 256; }

// E2B. Los 20 lectores comparten KV con las capas 13 o 14 (índices desde 0).
constexpr uint64_t kv_bytes(int ctx, int block, KV type) {
    const auto local = std::min(pad256(ctx), pad256(512 + block));
    const auto elements = 2 * (3 * 512 * pad256(ctx) + 12 * 256 * local);
    const int bytes_per_32 = type == KV::f16 ? 64 : type == KV::q8 ? 34 : 18;
    return elements / 32 * bytes_per_32;
}

inline void check_length(uint64_t tokens, int limit, int ctx) {
    if (!tokens || limit <= 0 || limit >= ctx || tokens > uint64_t(ctx - limit))
        throw std::runtime_error("Entrada de " + std::to_string(tokens) +
            " tokens y salida solicitada incompatibles con --ctx. No se trunca.");
}

inline void check_memory(uint64_t available, uint64_t weights, const Options &o) {
    if (o.disk) weights = 600 * MiB;    // dos capas, embeddings y lotes grandes
    const auto extra = kv_bytes(o.ctx, o.block, o.kv) + o.reserve_mib * MiB +
                       (o.backend=="cpu" ? 0 : o.npu_mib * MiB);
    if (available && (available < extra || weights > available - extra))
        throw std::runtime_error("RAM compartida insuficiente para GGUF + KV + reserva. "
            "Disponibles " + std::to_string(available / MiB) + " MiB, previstos " +
            std::to_string((weights + extra) / MiB) + " MiB.");
}
void bind_big(int threads);
// Ruta del borrador, o vacío. auto busca junto al modelo y al ejecutable.
std::string find_draft(const Options &o);
// Ruta de la cabeza rápida, o vacío. Mismo criterio.
std::string find_head(const Options &o);
// Ruta del codificador de imágenes de Gemma, o vacío. Sin --mmproj lo busca junto al modelo.
std::string find_mmproj(const Options &o);
long peak_kib();
void generate(const Options &);
void decide(const Options &);
} // namespace edge
