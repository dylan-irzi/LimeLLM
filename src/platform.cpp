#include "policy.hpp"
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
