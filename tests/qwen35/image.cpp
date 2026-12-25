// Lectura y reescalado de imágenes. Las sumas de control salen de Pillow 12.1 con las mismas
// imágenes: el resultado debe coincidir byte a byte.
#include "decision.hpp"
#include "image.hpp"
#include <cstdio>
using namespace edge;
static int failures = 0;
static void check(bool ok, const char *what) {
    if (!ok) { std::printf("FALLO: %s\n", what); ++failures; }
}
template <class F> static bool fails(F f) {
    try { f(); } catch (const std::invalid_argument &) { return true; } catch (...) {}
    return false;
}
static image::Rgb pattern(int w, int h) {
    image::Rgb a{w, h, {}};
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) for (int c = 0; c < 3; ++c) a.data.push_back(uint8_t(x * 37 + y * 91 + c * 53 + x * y * 7));
    return a;
}
static uint32_t sum(const image::Rgb &a) {
    uint32_t h = 2166136261u;
    for (auto x : a.data) h = (h ^ x) * 16777619u;
    return h;
}

int main() {
    const struct { int w, h, W, H; uint32_t sum; } cases[] = {{23, 17, 64, 32, 0xc3097ab6u}, {97, 61, 32, 64, 0x219c247au}, {64, 64, 64, 96, 0x426665a8u},
                                                              {33, 200, 96, 32, 0xea37ae82u}, {300, 7, 320, 32, 0x72c8b2du}};
    for (auto &c : cases) check(sum(image::resize(pattern(c.w, c.h), c.W, c.H)) == c.sum, "reescalado distinto del de Pillow");

    const auto rgb = decision::unbase64("iVBORw0KGgoAAAANSUhEUgAAAAUAAAADCAIAAADUVFKvAAAAHElEQVR4nGNkMM1SRQKM0ROO6iABxm2vFYyRAADoygpEezMO7gAAAABJRU5ErkJggg==");
    const auto rgba = decision::unbase64("iVBORw0KGgoAAAANSUhEUgAAAAUAAAADCAYAAABbNsX4AAAAH0lEQVR4nGNkMM2ar4oGGKMnHP2lgwYYt71WCDVGAwC7qg5Ch8Qa4AAAAABJRU5ErkJggg==");
    const auto jpeg = decision::unbase64(
        "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAoHBwgHBgoICAgLCgoLDhgQDg0NDh0VFhEYIx8lJCIfIiEmKzcvJik0KSEiMEExNDk7Pj4+JS5ESUM8SDc9Pjv/2wBDAQoLCw4NDhwQEBw7KCIoOzs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozv/"
        "wAARCAAIABADASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAAb/xAAUEAEAAAAAAAAAAAAAAAAAAAAA/8QAFQEBAQAAAAAAAAAAAAAAAAAABAf/xAAUEQEAAAAAAAAAAAAAAAAAAAAA/9oADAMBAAIRAxEAPwCcAEUJ/9k=");
    check(sum(image::decode(rgb)) == 0x90d598c3u, "PNG");
    check(sum(image::decode(rgba)) == 0x90d598c3u, "PNG con transparencia: se descarta");
    const auto red = image::decode(jpeg);
    check(red.width == 16 && red.height == 8 && std::abs(red.data[0] - 200) < 4 && std::abs(red.data[1] - 30) < 4 && std::abs(red.data[2] - 60) < 4, "JPEG");
    for (const auto &file : {std::string(), std::string("GIF89a"), rgb.substr(0, 20), rgb.substr(0, 60), std::string("\xff\xd8\xff")}) check(fails([&] { image::decode(file); }), "admite una imagen dañada");
    auto huge = rgb;                                // dice medir 60000 x 60000
    for (int i : {16, 20}) { huge[i] = huge[i + 1] = 0; huge[i + 2] = char(60000 >> 8); huge[i + 3] = char(60000 & 255); }
    check(fails([&] { image::decode(huge); }), "admite una imagen gigante");

    // Giros EXIF, de 1 a 8, con los dos órdenes de bytes.
    const uint32_t turned[] = {0x90d598c3u, 0x500deaabu, 0x670688c3u, 0xd661dc43u, 0x64ced7f7u, 0xb35bc2ffu, 0x04ccf897u, 0x2016bddfu};
    for (int t = 1; t <= 8; ++t) {
        const auto a = image::apply(pattern(5, 3), t);
        check(sum(a) == turned[t - 1] && a.width == (t < 5 ? 5 : 3) && a.height == (t < 5 ? 3 : 5), "giro distinto del de Pillow");
        for (const bool little : {true, false}) {
            const auto number = [&](uint32_t v, int n) { std::string s; for (int i = 0; i < n; ++i) s += char(v >> 8 * (little ? i : n - 1 - i)); return s; };
            const auto entry = [&](int tag, uint32_t v) { return number(tag, 2) + number(3, 2) + number(1, 4) + number(v, 2) + std::string(2, '\0'); };
            const std::string exif = std::string("Exif\0\0", 6) + (little ? "II" : "MM") + number(42, 2) + number(8, 4) + number(2, 2) + entry(0x100, 7) + entry(0x112, t) + number(0, 4);
            const std::string file = jpeg.substr(0, 2) + "\xff\xe1" + char(0) + char(exif.size() + 2) + exif + jpeg.substr(2);
            check(image::turn(file) == t && image::size(file) == std::pair<int, int>(t < 5 ? 16 : 8, t < 5 ? 8 : 16) && image::decode(file).width == (t < 5 ? 16 : 8), "giro EXIF");
            for (size_t n = 0; n < exif.size() + 6; ++n) image::turn(file.substr(0, n));     // cortado no lee fuera
        }
    }
    check(image::turn(jpeg) == 1 && image::turn(rgb) == 1 && image::turn("") == 1, "giro sin EXIF");

    const int least = 65536, most = 1600 * 1024;
    using Size = std::pair<int, int>;
    check(image::fit(1280, 720, 32, least, most) == Size(1280, 704) && image::fit(500, 281, 32, least, most) == Size(512, 288) &&
          image::fit(200, 333, 32, least, most) == Size(224, 352) && image::fit(1920, 1440, 32, least, most) == Size(1472, 1088), "tamaño ajustado");
    for (const auto &[w, h] : {Size{1, 1}, {1, 200}, {200, 1}, {8000, 6000}, {31, 6000}}) {
        const auto s = image::fit(w, h, 32, least, most);
        check(s.first % 32 == 0 && s.second % 32 == 0 && s.first > 0 && s.second > 0 && int64_t(s.first) * s.second <= most, "tamaño fuera de los límites");
    }
    check(fails([] { image::fit(1, 201, 32, least, most); }), "admite una imagen demasiado alargada");
    // Los valores salen de la fórmula de transformers.
    check(image::fill(1000, 640, 48, 280) == Size(960, 624) && image::fill(1, 1, 48, 280) == Size(768, 768) && image::fill(4000, 3000, 48, 280) == Size(912, 672) &&
          image::fill(3, 1000, 48, 280) == Size(48, 13440) && image::fill(9000, 10, 48, 280) == Size(13440, 48) && image::fill(320, 120, 48, 70) == Size(624, 240) &&
          image::fill(600, 900, 48, 1120) == Size(1296, 1920), "tamaño para Gemma 4");
    std::puts(failures ? "archivos de imagen: hay fallos" : "archivos de imagen: bien");
    return failures ? 1 : 0;
}
