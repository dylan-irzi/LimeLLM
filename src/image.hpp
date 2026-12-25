// Imágenes para el modelo: descodifica PNG o JPEG y ajusta su tamaño como lo hace la biblioteca
// Pillow, que es la que se usó al entrenarlo. Un reescalado distinto cambia las respuestas.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
extern "C" {
#include "wuffs/wuffs-image.h"
}

namespace edge::image {
struct Rgb { int width = 0, height = 0; std::vector<uint8_t> data; };
constexpr int64_t kLargest = 50000000;              // píxeles que se aceptan al descodificar

[[noreturn]] inline void bad(const std::string &what) { throw std::invalid_argument(what); }

inline std::string load(const std::string &path) {
    std::error_code e;
    std::ifstream f(path, std::ios::binary);
    if (!f || !std::filesystem::is_regular_file(path, e)) bad("No se pudo abrir la imagen " + path);
    return {std::istreambuf_iterator<char>(f), {}};
}

// Giro que la cámara pide aplicar, en los metadatos EXIF de un JPEG: de 1, ninguno, a 8. Desde 5
// se intercambian los lados. Los móviles guardan así las fotos verticales.
inline int turn(const std::string &file) {
    const auto byte = [&](size_t i) -> uint32_t { return i < file.size() ? uint8_t(file[i]) : 0; };
    if (file.rfind("\xff\xd8", 0)) return 1;
    for (size_t at = 2; at + 10 <= file.size() && byte(at) == 0xff && byte(at + 1) != 0xda;) {
        const size_t size = byte(at + 2) << 8 | byte(at + 3), tiff = at + 10;
        if (byte(at + 1) != 0xe1 || file.compare(at + 4, 6, "Exif\0\0", 6)) { at += 2 + size; continue; }
        const bool little = byte(tiff) == 'I';
        const auto number = [&](size_t i, int bytes) { uint32_t v = 0; for (int k = 0; k < bytes; ++k) v |= byte(tiff + i + (little ? k : bytes - 1 - k)) << 8 * k; return v; };
        const size_t list = number(4, 4);
        for (uint32_t i = 0; i < number(list, 2); ++i) if (const size_t entry = list + 2 + size_t(i) * 12; number(entry, 2) == 0x112) {
            const int v = int(number(entry + 8, 2));
            return v >= 1 && v <= 8 ? v : 1;
        }
        return 1;
    }
    return 1;
}
inline Rgb apply(Rgb in, int turn) {
    if (turn == 1) return in;
    const bool swap = turn >= 5;
    Rgb out{swap ? in.height : in.width, swap ? in.width : in.height, std::vector<uint8_t>(in.data.size())};
    uint8_t *to = out.data.data();
    for (int y = 0; y < out.height; ++y) for (int x = 0; x < out.width; ++x, to += 3) {
        int u = swap ? y : x, v = swap ? x : y;
        if (turn == 2 || turn == 3 || turn == 7 || turn == 8) u = in.width - 1 - u;
        if (turn == 3 || turn == 4 || turn == 6 || turn == 7) v = in.height - 1 - v;
        std::copy_n(&in.data[(size_t(v) * in.width + u) * 3], 3, to);
    }
    return out;
}

// Anchura y altura una vez girada.
inline std::pair<int, int> size(const std::string &file) {
    int w = 0, h = 0;
    if (file.rfind("\x89PNG\r\n\x1a\n", 0) && file.rfind("\xff\xd8\xff", 0)) bad("La imagen debe ser PNG o JPEG");
    if (!wuffs_image_info_from_memory(reinterpret_cast<const uint8_t *>(file.data()), file.size(), &w, &h) || w <= 0 || h <= 0) bad("Imagen dañada");
    if (int64_t(w) * h > kLargest) bad("Imagen demasiado grande: hasta " + std::to_string(kLargest / 1000000) + " megapíxeles");
    if (turn(file) >= 5) std::swap(w, h);
    return {w, h};
}
inline Rgb decode(const std::string &file) {
    size(file);                                     // rechaza lo que no se puede leer
    int w = 0, h = 0;
    std::unique_ptr<uint8_t, void (*)(void *)> p(wuffs_image_load_rgb_from_memory(reinterpret_cast<const uint8_t *>(file.data()), file.size(), &w, &h), wuffs_image_free);
    if (!p || w <= 0 || h <= 0) bad("Imagen dañada");
    return apply({w, h, std::vector<uint8_t>(p.get(), p.get() + size_t(w) * h * 3)}, turn(file));
}

// Tamaño con el que se lee una imagen: lados múltiplos de side y entre least y most píxeles.
inline std::pair<int, int> fit(int width, int height, int side, int least, int most) {
    const double w = width, h = height;
    if (std::max(w, h) > 200 * std::min(w, h)) bad("Imagen demasiado alargada: un lado mide más de 200 veces el otro");
    int64_t y = int64_t(std::nearbyint(h / side)) * side, x = int64_t(std::nearbyint(w / side)) * side;
    if (x * y > most) {
        const double by = std::sqrt(h * w / most);
        y = int64_t(std::floor(h / by / side)) * side;
        x = int64_t(std::floor(w / by / side)) * side;
    } else if (x * y < least) {
        const double by = std::sqrt(least / (h * w));
        y = int64_t(std::ceil(h * by / side)) * side;
        x = int64_t(std::ceil(w * by / side)) * side;
    }
    return {int(std::max<int64_t>(side, x)), int(std::max<int64_t>(side, y))};
}

// El de Gemma 4: el mayor de lados múltiplos de side que cabe en tokens cuadrados. Amplía las pequeñas.
inline std::pair<int, int> fill(int width, int height, int side, int tokens) {
    const double by = std::sqrt(double(int64_t(tokens) * side * side) / double(int64_t(width) * height));
    int64_t y = int64_t(std::floor(by * height / side)), x = int64_t(std::floor(by * width / side));
    if (!y) { y = 1; x = std::min(width / height, tokens); }
    if (!x) { x = 1; y = std::min(height / width, tokens); }
    return {int(x) * side, int(y) * side};
}

// Interpolación bicúbica en enteros. Al reducir, el filtro se ensancha para promediar.
class Filter {
    static constexpr int kBits = 22;
    static double cubic(double x) {
        x = std::fabs(x);
        if (x < 1) return (1.5 * x - 2.5) * x * x + 1;
        return x < 2 ? (((x - 5) * x + 8) * x - 4) * -.5 : 0;
    }
    static uint8_t clip(int v) { v >>= kBits; return uint8_t(v < 0 ? 0 : v > 255 ? 255 : v); }
    int taps;
    std::vector<int> first, count;
    std::vector<int32_t> weight;
public:
    Filter(int from, int to) : first(to), count(to) {
        const double scale = double(from) / to, wide = std::max(1., scale), reach = 2 * wide;
        taps = int(std::ceil(reach)) * 2 + 1;
        weight.resize(size_t(to) * taps);
        std::vector<double> w(taps);
        for (int i = 0; i < to; ++i) {
            const double center = (i + .5) * scale;
            first[i] = std::max(0, int(center - reach + .5));
            count[i] = std::min(from, int(center + reach + .5)) - first[i];
            double sum = 0;
            for (int j = 0; j < count[i]; ++j) sum += w[j] = cubic((j + first[i] - center + .5) * (1 / wide));
            for (int j = 0; j < count[i]; ++j) {
                const double v = sum != 0 ? w[j] / sum : w[j];
                weight[size_t(i) * taps + j] = int32_t(v * (1 << kBits) + (v < 0 ? -.5 : .5));
            }
        }
    }
    // Anchura de una fila.
    void across(const uint8_t *from, uint8_t *to) const {
        for (size_t i = 0; i < first.size(); ++i) {
            const int32_t *k = &weight[i * taps];
            const uint8_t *p = from + size_t(first[i]) * 3;
            int s[3] = {1 << (kBits - 1), 1 << (kBits - 1), 1 << (kBits - 1)};
            for (int j = 0; j < count[i]; ++j) for (int c = 0; c < 3; ++c) s[c] += p[j * 3 + c] * k[j];
            for (int c = 0; c < 3; ++c) to[i * 3 + c] = clip(s[c]);
        }
    }
    // Fila i del resultado a partir de las filas de from, de n bytes.
    void down(const uint8_t *from, size_t n, int i, uint8_t *to, std::vector<int32_t> &sum) const {
        sum.assign(n, 1 << (kBits - 1));
        for (int j = 0; j < count[i]; ++j) {
            const uint8_t *p = from + size_t(first[i] + j) * n;
            const int32_t k = weight[size_t(i) * taps + j];
            for (size_t b = 0; b < n; ++b) sum[b] += p[b] * k;
        }
        for (size_t b = 0; b < n; ++b) to[b] = clip(sum[b]);
    }
};
inline Rgb resize(Rgb in, int width, int height) {
    if (in.width != width) {
        const Filter f(in.width, width);
        Rgb out{width, in.height, std::vector<uint8_t>(size_t(width) * in.height * 3)};
        for (int y = 0; y < in.height; ++y) f.across(&in.data[size_t(y) * in.width * 3], &out.data[size_t(y) * width * 3]);
        in = std::move(out);
    }
    if (in.height != height) {
        const Filter f(in.height, height);
        Rgb out{width, height, std::vector<uint8_t>(size_t(width) * height * 3)};
        std::vector<int32_t> sum;
        for (int y = 0; y < height; ++y) f.down(in.data.data(), size_t(width) * 3, y, &out.data[size_t(y) * width * 3], sum);
        in = std::move(out);
    }
    return in;
}
} // namespace edge::image
