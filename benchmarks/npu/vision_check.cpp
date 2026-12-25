// Compara un codificador de imágenes con los valores que guardan decision-ref o gemma-ref con
// REF_IMAGES. Da, por imagen, el parecido de sus tokens y el tiempo.
// Uso, con SenseNova: vision-check mmproj.gguf referencia.bin|- MiB-de-NPU hilos tokens-por-imagen < peticiones.jsonl
//      con Gemma 4:   vision-check mmproj.gguf referencia.bin|- MiB-de-NPU hilos tokens-por-imagen imagen...
#include "decision.hpp"
#include "gemma4/vision.hpp"
#include "image.hpp"
#include "qwen35/vision.hpp"
#include <iostream>
using namespace edge;

template <class Vision, class Size>
static int check(char **argv, int D, const std::vector<std::string> &files, Size fit) {
    const int side = Vision::kToken;
    Vision v(argv[1], std::atoi(argv[4]), uint64_t(std::atoi(argv[3])) << 20, std::atoi(argv[5]), D, 0);
    std::ifstream ref(argv[2], std::ios::binary);
    bool ok = true;
    for (const auto &file : files) {
        const auto start = std::chrono::steady_clock::now();
        const auto ms = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(); };
        auto rgb = image::decode(file);
        const std::pair<int, int> size = fit(v, rgb.width, rgb.height);
        std::printf("%dx%d -> %dx%d", rgb.width, rgb.height, size.first, size.second);
        rgb = image::resize(std::move(rgb), size.first, size.second);
        const double ready = ms();
        const int n = size.first / side * (size.second / side);
        std::vector<float> y(size_t(n) * D), r(y.size());
        v.read(rgb.data.data(), rgb.width, rgb.height, y.data());
        std::printf(", %d tokens, preparar %.0f ms, leer %.0f ms", n, ready, ms() - ready);
        int32_t h[2];
        if (ref.read(reinterpret_cast<char *>(h), 8)) {
            if (h[0] != n || h[1] != D || !ref.read(reinterpret_cast<char *>(r.data()), r.size() * 4)) { std::printf(", la referencia tiene %d tokens\n", h[0]); return 1; }
            double worst = 1, sum = 0;
            for (int t = 0; t < n; ++t) {
                double a = 0, b = 0, c = 0;
                for (int k = 0; k < D; ++k) { const double p = y[size_t(t) * D + k], q = r[size_t(t) * D + k]; a += p * p; b += q * q; c += p * q; }
                const double cosine = c / std::sqrt(a * b);
                worst = std::min(worst, cosine);
                sum += cosine / n;
            }
            std::printf(", coseno medio %.5f, peor %.5f", sum, worst);
            ok &= sum > .98;
        }
        std::puts("");
    }
    const auto s = v.stats();
    std::printf("carga %.0f ms, NPU %.0f MiB y %d productos en %.0f ms, CPU %.0f MiB y %d productos, fallos %d\n", s.load_ms, s.npu_bytes / 1048576., int(s.npu_jobs), s.npu_ms, s.cpu_bytes / 1048576., int(s.cpu_jobs), int(s.failed));
    return !ok || s.failed;
}

int main(int argc, char **argv) {
    if (argc < 6) { std::puts("Uso: vision-check mmproj.gguf referencia.bin|- MiB-de-NPU hilos tokens-por-imagen [imagen...] [< peticiones.jsonl]"); return 2; }
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    const int most = std::atoi(argv[5]);
    std::vector<std::string> files;
    if (argc > 6) {
        for (int i = 6; i < argc; ++i) files.push_back(image::load(argv[i]));
        return check<gemma4::Vision>(argv, 1536, files, [&](auto &, int w, int h) { return image::fill(w, h, gemma4::Vision::kToken, most); });
    }
    for (std::string line; std::getline(std::cin, line);) for (const auto &i : decision::parse(decision::json::parse(line), 255).images) files.push_back(i.path ? image::load(i.data) : i.data);
    return check<qwen35::Vision>(argv, 2560, files, [&](auto &v, int w, int h) { constexpr int side = qwen35::Vision::kToken; return image::fit(w, h, side, v.least, std::min(v.most, most * side * side)); });
}
