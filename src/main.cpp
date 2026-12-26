#include "policy.hpp"
#include "gemma4/own.hpp"
#include <charconv>
#include <fstream>
#include <iostream>
#include <iterator>
#include <set>

namespace {
int number(const std::string &s, int lo, int hi) {
    int n = 0;
    const auto end = s.data() + s.size();
    auto r = std::from_chars(s.data(), end, n);
    if (r.ec != std::errc{} || r.ptr != end || n < lo || n > hi)
        throw std::runtime_error("Número fuera de rango o inválido: " + s);
    return n;
}

edge::Options parse(int argc, char **argv) {
    edge::Options o;
    bool block = false;
    std::set<std::string> seen;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        if (!seen.insert(k).second && k != "--image") throw std::runtime_error("Opción repetida: " + k);
        if (k == "--big") { o.big = true; continue; }
#ifdef EDGE_NPU2
        if (k == "--disk") { o.disk = true; continue; }
#endif
        if (++i == argc) throw std::runtime_error("Falta el valor de " + k);
        std::string v = argv[i];
        if (k == "--model") o.model = v;
#ifdef EDGE_RKNN
        else if (k == "--backend") {
            if (v!="cpu" && v!="hybrid" && v!="auto")
                throw std::runtime_error("Backend inválido");
            o.backend=v;
        }
        else if (k == "--npu-mib") o.npu_mib=number(v,24,4096);
#endif
        else if (k == "--ctx") o.ctx = number(v, 256, 131072);
        else if (k == "--block") { o.block = number(v, 1, 8192); block = true; }
        else if (k == "--threads") o.threads = number(v, 1, 64);
        else if (k == "--reserve-mib") o.reserve_mib = number(v, 0, 65536);
        else if (k == "--max-new") o.limit = number(v, 1, 131071);
        else if (k == "--question") o.question = v;
        else if (k == "--draft") o.draft = v;
        else if (k == "--motor") {
            if (v != "propio" && v != "llama") throw std::runtime_error("Motor inválido: " + v);
            o.motor = v;
        }
        else if (k == "--draft-max") o.draft_max = number(v, 1, 15);
        else if (k == "--kv-cache") o.cache = v;
        else if (k == "--head") o.head = v;
        else if (k == "--decide") o.request = v;
        else if (k == "--image") o.images.push_back(v);
        else if (k == "--mmproj") o.mmproj = v;
        else if (k == "--image-tokens") o.image_tokens = number(v, 64, 1600);
        else if (k == "--prompt") o.prompt = v;
        else if (k == "--file") {
            std::ifstream f(v, std::ios::binary);
            if (!f) throw std::runtime_error("No se pudo abrir " + v);
            o.prompt.assign(std::istreambuf_iterator<char>(f), {});
            if (f.bad()) throw std::runtime_error("Error leyendo la entrada");
        } else if (k == "--needle") {
            number(v, 100000, 999999);
            if (v.size() != 6) throw std::runtime_error("Se necesitan seis dígitos");
            o.needle = v;
        } else if (k == "--depth") o.depth = number(v, 0, 100);
        else if (k == "--kv") {
            if (v == "q8_0") o.kv = edge::KV::q8;
            else if (v == "q4_0") o.kv = edge::KV::q4;
            else if (v == "f16") o.kv = edge::KV::f16;
            else throw std::runtime_error("KV no admitida: " + v);
        } else throw std::runtime_error("Opción desconocida: " + k);
    }
    if (!o.request.empty()) {
        for (const auto &k : seen)
            if (k != "--model" && k != "--decide" && k != "--mmproj" && k != "--image-tokens" && k != "--ctx" && k != "--threads" && k != "--big" && k != "--backend" &&
                k != "--npu-mib" && k != "--reserve-mib")
                throw std::runtime_error(k + " no se usa con --decide");
        if (seen.count("--image-tokens") && o.mmproj.empty()) throw std::runtime_error("--image-tokens necesita --mmproj");
        if (o.model.empty()) throw std::runtime_error("Falta --model");
        if (!seen.count("--npu-mib")) o.npu_mib = 4096;     // caben todas sus matrices
        return o;
    }
    if (o.images.empty() && (seen.count("--mmproj") || seen.count("--image-tokens"))) throw std::runtime_error("--mmproj y --image-tokens necesitan --image o --decide");
    if (!o.images.empty() && !o.needle.empty()) throw std::runtime_error("--image no se usa con --needle");
    if (o.image_tokens && (o.image_tokens < 70 || o.image_tokens > 1120)) throw std::runtime_error("--image-tokens fuera de rango: de 70 a 1120 con --image");
    if (!o.images.empty() && !seen.count("--prompt") && !seen.count("--file")) {
        if (o.question.empty()) throw std::runtime_error("Falta el texto que acompaña a la imagen: --prompt, --file o --question");
        seen.insert("--prompt");                    // con una imagen basta la pregunta
    }
    if (o.npu_mib > 2048) throw std::runtime_error("--npu-mib fuera de rango: hasta 2048 al generar");
    if (o.model.empty() || seen.count("--prompt") + seen.count("--file") +
        seen.count("--needle") != 1 || (o.depth >= 0) != !o.needle.empty() ||
        (o.prompt.empty() && o.needle.empty() && (o.images.empty() || o.question.empty())) || o.limit >= o.ctx || o.block > o.ctx)
        throw std::runtime_error("Configuración inválida. Consulta --help.");
#ifdef EDGE_NPU2
    if (!seen.count("--backend") && (o.disk || o.block<32 || o.block%32)) o.backend = "cpu";
    if (o.backend!="cpu" && (o.block<32 || o.block%32))
        throw std::runtime_error("Usa bloques RKNN múltiplos de 32");
#else
    if (o.backend!="cpu" && o.block!=128 && o.block!=64 && o.block!=32)
        throw std::runtime_error("Usa bloques RKNN de 32, 64 o 128");
#endif
    if (o.disk && !block) o.block = std::min(2048, o.ctx);
    const bool drafting = o.draft != "auto" && o.draft != "off";
    if (drafting && o.draft_max >= o.block) throw std::runtime_error("--draft-max debe ser menor que --block");
    if (o.disk && drafting) throw std::runtime_error("--draft no es compatible con --disk");
    if (o.disk && o.backend != "cpu") throw std::runtime_error("--disk solo funciona con --backend cpu");
    if (!o.disk && o.block > 512) throw std::runtime_error("--block admite hasta 512 sin --disk");
#ifndef EDGE_NPU2
    if (o.motor == "llama" && (seen.count("--kv-cache") || seen.count("--head")))
        throw std::runtime_error("--kv-cache y --head necesitan --motor propio en este ejecutable");
#endif
#ifndef EDGE_NPU2
    if (o.motor == "propio" && o.backend == "hybrid") throw std::runtime_error("--motor propio solo usa la CPU en este ejecutable");
#endif
    if (!o.cache.empty() && o.motor == "llama" && o.question.empty() && o.needle.empty())
        throw std::runtime_error("--kv-cache necesita --question");
    return o;
}
}

int main(int argc, char **argv) {
    if (argc == 2 && std::string(argv[1]) == "--help") {
        std::cout << "limellm --model E2B.gguf (--prompt TEXTO | --file RUTA | "
                     "--needle 123456 --depth 0..100)\n"
                     "  [--ctx 8192] [--max-new 64] [--block 128] [--threads 4] "
                     "[--big] [--kv f16|q8_0|q4_0] [--reserve-mib 1024]\n"
                     "  [--motor llama|propio] [--draft auto|off|BORRADOR.gguf] [--draft-max 3]\n"
                     "  [--question TEXTO] [--kv-cache RUTA] [--head auto|off|CABEZA.bin]\n"
                     "  [--image FOTO.jpg|.png]... [--mmproj mmproj-gemma-4-E2B-it.gguf] [--image-tokens 280]\n"
                     "limellm --model SenseNova-Decision.gguf --decide PETICION.json|-\n"
                     "  [--mmproj mmproj-SenseNova-Decision.gguf] [--image-tokens 1600] [--ctx 8192]\n";
#ifdef EDGE_RKNN
        std::cout << "  [--backend auto|cpu|hybrid] [--npu-mib 1024]\n"
                     "  [--disk]\n";
#endif
        return 0;
    }
    try {
        auto o = parse(argc, argv);
        if (o.big) edge::bind_big(o.threads);
#ifdef EDGE_NPU2
        // Por defecto también en los A76, sin exigirlo.
        else try { edge::bind_big(o.threads); } catch (const std::exception &) {}
#endif
        if (!o.request.empty()) edge::decide(o);
        else if (o.motor == "propio") edge::gemma4::generate_text(o);
        else edge::generate(o);
    } catch (const std::exception &e) {
        std::cerr << "limellm: " << e.what() << '\n';
        return 1;
    }
}
