// Pesos en disco, capa a capa. Idea de AirLLM (Apache 2.0), implementación propia:
// solo la capa en uso y la siguiente están en RAM. Un hilo adelanta la siguiente
// mientras se calcula la actual y la usada se expulsa de la caché de páginas.
// Trabaja sobre el mmap de llama.cpp: si una página falta, el kernel la vuelve a leer.
#pragma once
#include "ggml.h"
#include "gguf.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace edge {
class LayerStream {
    static constexpr int kOutput = 1000;        // token_embd como matriz de salida
    struct Range { uint64_t from, to; };
    int fd = -1;
    std::map<int, std::vector<Range>> ranges;
    std::unordered_map<std::string, std::pair<int, uint64_t>> tensors;      // capa y posición en el archivo
    char *base = nullptr;
    int current = -1;

    std::thread reader;
    std::mutex lock;
    std::condition_variable wake;
    int wanted = -1, finished = -1;
    bool quit = false;
    std::map<int, int> follow;

    void release(int layer) {
        const uint64_t page = sysconf(_SC_PAGESIZE);
        for (auto r : ranges[layer]) {
            const uint64_t from = (r.from + page - 1) / page * page, to = r.to / page * page;
            if (from >= to) continue;
            if (base) madvise(base + from, to - from, MADV_DONTNEED);
            posix_fadvise(fd, from, to - from, POSIX_FADV_DONTNEED);
        }
    }
    void read(int layer) {
        static thread_local std::vector<char> sink(1 << 20);
        for (auto r : ranges[layer]) for (uint64_t at = r.from; at < r.to;) {
            { std::lock_guard<std::mutex> hold(lock); if (quit || wanted != layer) return; }
            const auto n = pread(fd, sink.data(), std::min<uint64_t>(sink.size(), r.to - at), at);
            if (n <= 0) return;
            at += n;
            bytes += n;
        }
    }

public:
    std::atomic<uint64_t> bytes{0};
    uint64_t wait_us = 0, swaps = 0;
    long peak_kib = 0;

    static long rss_kib() {
        long pages = 0, all = 0;
        if (FILE *f = std::fopen("/proc/self/statm", "r")) { if (std::fscanf(f, "%ld %ld", &all, &pages) != 2) pages = 0; std::fclose(f); }
        return pages * (sysconf(_SC_PAGESIZE) / 1024);
    }

    explicit LayerStream(const std::string &file) {
        std::unique_ptr<gguf_context, decltype(&gguf_free)> meta(gguf_init_from_file(file.c_str(), {true, nullptr}), gguf_free);
        fd = open(file.c_str(), O_RDONLY | O_CLOEXEC);
        if (!meta || fd < 0) throw std::runtime_error("disco: no se pudo abrir el GGUF");
        for (int64_t i = 0; i < gguf_get_n_tensors(meta.get()); ++i) {
            const std::string name = gguf_get_tensor_name(meta.get(), i);
            const uint64_t at = gguf_get_data_offset(meta.get()) + gguf_get_tensor_offset(meta.get(), i);
            int layer;
            if (name.rfind("blk.", 0) == 0) layer = std::atoi(name.c_str() + 4);
            else if (name == "token_embd.weight") layer = kOutput;
            else continue;
            tensors[name] = {layer, at};
            auto &v = ranges[layer];
            const Range r{at, at + gguf_get_tensor_size(meta.get(), i)};
            if (!v.empty() && r.from - v.back().to < 4096) v.back().to = r.to; else v.push_back(r);
        }
        reader = std::thread([this] {
            std::unique_lock<std::mutex> hold(lock);
            for (;;) {
                wake.wait(hold, [&] { return quit || (wanted >= 0 && finished != wanted); });
                if (quit) return;
                const int layer = wanted;
                hold.unlock();
                read(layer);
                hold.lock();
                if (wanted == layer) finished = layer;
                wake.notify_all();
            }
        });
    }
    ~LayerStream() {
        { std::lock_guard<std::mutex> hold(lock); quit = true; }
        wake.notify_all();
        reader.join();
        close(fd);
    }
    // Hilo 0, al empezar cada nodo. Los demás ya terminaron el anterior.
    void node(const ggml_tensor *op) {
        if (op->op != GGML_OP_MUL_MAT || !op->src[0]) return;
        const auto it = tensors.find(op->src[0]->name);
        if (it == tensors.end() || it->second.first == current) return;
        const int layer = it->second.first;
        if (!base) {
            base = static_cast<char *>(op->src[0]->data) - it->second.second;
            for (auto &r : ranges) release(r.first);        // la carga inicial pudo dejar el modelo en RAM
        }
        else if (current >= 0) { release(current); follow[current] = layer; }
        current = layer;
        ++swaps;
        const auto t0 = std::chrono::steady_clock::now();
        {
            std::unique_lock<std::mutex> hold(lock);
            if (wanted != layer) { wanted = layer; finished = -1; wake.notify_all(); }
            wake.wait(hold, [&] { return finished == layer; });
        }
        wait_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
        peak_kib = std::max(peak_kib, rss_kib());
        // El prefill no ejecuta las capas 15-34: la sucesora es la última observada.
        const auto known = follow.find(layer);
        const int next = known != follow.end() ? known->second : layer == kOutput ? 0 : ranges.count(layer + 1) ? layer + 1 : kOutput;
        { std::lock_guard<std::mutex> hold(lock); wanted = next; finished = -1; }
        wake.notify_all();
    }
};
} // namespace edge
