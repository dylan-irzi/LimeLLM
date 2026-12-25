// Imágenes para Gemma 4. Archivo aparte porque sus núcleos de CPU necesitan sdot y FP16.
#include "picture.hpp"
#include "gemma4/vision.hpp"
#include "image.hpp"
#include "runtime.hpp"
#include <filesystem>
#include <malloc.h>

namespace edge {
using gemma4::Vision;

Pictures::Pictures(const Options &o) : o(o), encoder(find_mmproj(o)) {
    const auto start = Clock::now();
    if (encoder.empty()) throw std::runtime_error("Para leer imágenes hace falta el archivo mmproj de Gemma 4 E2B: indícalo con --mmproj o déjalo junto al modelo");
    std::error_code e;
    const uint64_t kind = std::filesystem::file_size(encoder, e);
    if (e) throw std::runtime_error("No se pudo abrir " + encoder);
    constexpr int side = Vision::kToken;
    for (const auto &path : o.images) {
        auto rgb = image::decode(image::load(path));
        const auto size = image::fill(rgb.width, rgb.height, side, o.image_tokens ? o.image_tokens : Vision::kUsual);
        rgb = image::resize(std::move(rgb), size.first, size.second);
        uint64_t mark = 14695981039346656037ull ^ kind ^ uint64_t(size.first) << 32;      // FNV-1a
        for (const uint8_t b : rgb.data) mark = (mark ^ b) * 1099511628211ull;
        list.push_back({size.first / side * (size.second / side), mark, size.first, size.second, std::move(rgb.data)});
        tokens += list.back().tokens;
    }
    open_ms = ms(start, Clock::now());
}

void Pictures::read(uint64_t available) {
    int longest = 0;
    for (const auto &p : list) longest = std::max(longest, p.tokens);
    auto vision = std::make_unique<Vision>(encoder, o.threads, o.backend == "cpu" ? 0 : o.npu_mib * MiB, longest, kWidth, available);
    const auto start = Clock::now();
    rows.resize(size_t(tokens) * kWidth);
    int at = 0;
    for (auto &p : list) {
        vision->read(p.rgb.data(), p.width, p.height, &rows[size_t(at) * kWidth]);
        at += p.tokens;
        p.rgb = {};
    }
    read_ms = ms(start, Clock::now());
    const auto s = vision->stats();
    load_ms = s.load_ms;
    npu_jobs = s.npu_jobs;
    npu_failed = s.failed;
    vision.reset();
    malloc_trim(0);                         // devuelve ya su memoria: la necesita el modelo de texto
}
} // namespace edge
