#include "policy.hpp"
#include <filesystem>
#include <fstream>
#include <sched.h>
#include <sys/resource.h>
#include <vector>

namespace edge {
long peak_kib() {
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage)) throw std::runtime_error("getrusage falló");
    return usage.ru_maxrss;
}

static std::string beside(const Options &o, const char *name) {
    namespace fs = std::filesystem;
    std::error_code e;
    const auto exe = fs::read_symlink("/proc/self/exe", e).parent_path();
    for (const auto &dir : {fs::path(o.model).parent_path(), exe, exe.parent_path()}) {
        const auto file = dir / name;
        if (fs::is_regular_file(file, e)) return file.string();
    }
    return {};
}

std::string find_draft(const Options &o) {
    if (o.draft == "off") return {};
    if (o.draft != "auto") return o.draft;
    if (o.disk || o.draft_max >= o.block) return {};
    return beside(o, "gemma-4-E2B-it-assistant-q8_0.gguf");
}

std::string find_head(const Options &o) {
    if (o.head == "off") return {};
    if (o.head != "auto") return o.head;
    return o.disk ? std::string() : beside(o, "gemma-4-E2B-it-head.bin");
}

std::string find_mmproj(const Options &o) {
    if (!o.mmproj.empty()) return o.mmproj;
    std::error_code e;
    auto dir = std::filesystem::path(o.model).parent_path();
    for (const auto &f : std::filesystem::directory_iterator(dir.empty() ? "." : dir, e)) {
        const auto name = f.path().filename().string();
        if (!name.rfind("mmproj", 0) && name.find("gemma-4-E2B") != name.npos && f.path().extension() == ".gguf") return f.path().string();
    }
    return {};
}

// Respetar el cpuset del servicio. No suponer que los A76 son siempre CPU 4..7.
void bind_big(int threads) {
    cpu_set_t allowed, selected;
    CPU_ZERO(&selected);
    if (sched_getaffinity(0, sizeof allowed, &allowed))
        throw std::runtime_error("No se pudo leer la afinidad del proceso");
    std::vector<std::pair<int,int>> cores;
    int high = 0, low = 0;
    for (int i = 0; i < CPU_SETSIZE; ++i) {
        if (!CPU_ISSET(i, &allowed)) continue;
        int capacity;
        if (!(std::ifstream("/sys/devices/system/cpu/cpu" + std::to_string(i) +
                            "/cpu_capacity") >> capacity)) continue;
        high = std::max(high, capacity);
        low = low ? std::min(low, capacity) : capacity;
        cores.emplace_back(i, capacity);
    }
    for (auto [id, capacity] : cores)
        if (capacity == high) CPU_SET(id, &selected);
    if (high == low || CPU_COUNT(&selected) < threads ||
        sched_setaffinity(0, sizeof selected, &selected))
        throw std::runtime_error("No se puede aislar el clúster de alto rendimiento. "
                                 "Comprueba cpu_capacity y --threads o quita --big.");
}
} // namespace edge
