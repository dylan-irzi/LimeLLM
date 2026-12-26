#include "own.hpp"
#include "draft.hpp"
#ifdef EDGE_NPU2
#include "reader.hpp"
#include <thread>
#endif
#include "../prompt.hpp"
#include <chrono>
#include <filesystem>
#include <iostream>

namespace edge::gemma4 {
namespace {
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

uint64_t memory_available() {
    std::ifstream f("/proc/meminfo");
    std::string key, unit;
    for (uint64_t kib; f >> key >> kib; std::getline(f, unit)) if (key == "MemAvailable:") return kib * 1024;
    return 0;
}

#ifdef EDGE_NPU2
// Con menos tokens por leer, la CPU acaba antes de que la NPU cargue las matrices (1,4 s).
constexpr int64_t kLoadNpu = 320;
constexpr uint64_t kReadNpu = 600 * MiB;        // matrices de las 15 capas y memoria de trabajo
// Desde kOld tokens, la atención global: memoria de trabajo y otra copia de K y V de las tres capas globales.
uint64_t attention_memory(int64_t tokens, int64_t ctx) { return tokens > kOld ? OldAttention::footprint(6, 3, int(ctx / kOld)) : 0; }
#endif

// Fines de turno: los mismos que llama.cpp considera de fin de generación para Gemma 4.
bool ends(const tok::Gemma4 &tk, int32_t id) {
    const std::string &t = tk.text(id);
    return t == "<eos>" || t == "<turn|>" || t == "<|tool_response>" || t == "</s>";
}

// Una clave por posición para reconocer en disco un principio ya leído. Las filas de una imagen se
// identifican por su contenido.
std::vector<int32_t> cache_keys(const Tokens &ids, const Pictures *pictures) {
    std::vector<int32_t> keys(ids.begin(), ids.end());
    if (!pictures) return keys;
    std::vector<int32_t> rows;
    for (const auto &p : pictures->list) for (int i = 0; i < p.tokens; ++i) {
        const uint64_t h = (p.mark ^ uint64_t(i + 1) * 0x9e3779b97f4a7c15ull) * 0xff51afd7ed558ccdull;
        rows.push_back(int32_t(uint32_t(h >> 32) | 0x80000000u));
    }
    for (auto &k : keys) if (k < -1) k = rows[size_t(-2 - k)];
    return keys;
}
} // namespace

void generate_text(const Options &o) {
    if (o.disk) throw std::runtime_error("--disk no está en el motor propio: usa --motor llama");
    if (o.kv != KV::q8) throw std::runtime_error("El motor propio guarda la KV en INT8: quita --kv o usa --motor llama");
    const auto start = Clock::now();
    // Capas agrupadas, matriz de salida, PLE y borrador; más la KV, que crece con el contexto.
    const auto available = memory_available(), need = 1700 * MiB + kv_size(o.ctx) + o.reserve_mib * MiB;
    if (available && available < need)
        throw std::runtime_error("RAM insuficiente: hay " + std::to_string(available / MiB) + " MiB y se prevén " + std::to_string(need / MiB) + " con la reserva.");

    Text lm(o.model, o.threads, o.ctx);
    std::unique_ptr<FastHead> head;
    if (const auto file = find_head(o); !file.empty()) try {
        head = std::make_unique<FastHead>(file);
        lm.use_head(head.get());
    } catch (const std::exception &e) {
        head.reset();
        if (o.head != "auto") throw;
        std::cerr << "limellm: " << e.what() << ". Sigue con la matriz completa.\n";
    }
    std::unique_ptr<Draft> draft;
    if (const auto file = find_draft(o); !file.empty()) try {
        draft = std::make_unique<Draft>(file, lm);
    } catch (const std::exception &e) {
        if (o.draft != "auto") throw;
        std::cerr << "limellm: " << e.what() << ". Sigue sin borrador.\n";
    }
    std::unique_ptr<Pictures> pictures;
    if (!o.images.empty()) pictures = std::make_unique<Pictures>(o);

    int needle_pos = -1, doc = 0;
    const auto &tk = lm.tokenizer();
    const auto ids = prepare([&tk](const std::string &text, bool special) { return tk.encode(text, special); }, tk.bos(), o, pictures.get(), needle_pos, doc);
    const int total = int(ids.size());
    const auto ready = Clock::now();

    // KV en disco: se reutiliza todo el principio común con lo guardado, aunque el resto haya cambiado.
    std::vector<int32_t> keys;
    int64_t cached = 0;
    double load_ms = 0, save_ms = 0;
    if (!o.cache.empty()) {
        keys = cache_keys(ids, pictures.get());
        cached = lm.restore(o.cache, keys);
        load_ms = ms(ready, Clock::now());
    }
    if (pictures && std::any_of(ids.begin() + cached, ids.end(), [](int32_t id) { return id < -1; })) {
        const auto free = memory_available();
        pictures->read(free ? std::max(free, o.reserve_mib * MiB + 1) - o.reserve_mib * MiB : 0);
    }
    std::vector<Input> in(ids.size());
    for (int i = int(cached); i < total; ++i) {
        if (ids[i] < -1) in[i].row = pictures->row(-2 - ids[i]);
        else in[i].id = ids[i];
    }
    const auto begin = Clock::now();
#ifdef EDGE_NPU2
    std::unique_ptr<Reader> reader;
    std::thread freeing;
    struct Join { std::thread &t; ~Join() { if (t.joinable()) t.join(); } } join{freeing};
    qwen35::Stats npu{};
    if (const auto left = total - cached; o.backend == "hybrid" || (o.backend == "auto" && left >= kLoadNpu)) try {
        const auto free = memory_available(), most = uint64_t(o.npu_mib) * MiB;
        if (most < kReadNpu) throw std::runtime_error("La lectura con NPU necesita --npu-mib " + std::to_string(kReadNpu / MiB) + " o más");
        if (free && free < kReadNpu + attention_memory(total, o.ctx) + o.reserve_mib * MiB) throw std::runtime_error("RAM insuficiente para leer con la NPU");
        reader = std::make_unique<Reader>(o.model, lm, o.threads, most);
        if (!reader->stats().npu_bytes) throw std::runtime_error("La NPU no está disponible");
        lm.use_front(reader.get());
    } catch (const std::exception &e) {
        if (o.backend != "auto") throw;
        reader.reset();
        std::cerr << "limellm: " << e.what() << ". Lee con la CPU.\n";
    }
#endif
    if (!o.cache.empty() && cached < doc) {
        lm.eval(&in[cached], doc - int(cached), 0);
        const auto t = Clock::now();
        lm.save(o.cache, keys);
        save_ms = ms(t, Clock::now());
    }
    lm.eval(&in[lm.pos()], total - int(lm.pos()), 1);

    int32_t id;
    lm.choose(1, nullptr, &id);
    const auto prefilled = Clock::now();
#ifdef EDGE_NPU2
    if (reader) {                   // sus matrices ya no hacen falta: se sueltan mientras se escribe
        npu = reader->stats();
        lm.use_front(nullptr);
        freeing = std::thread([r = std::move(reader)]() mutable { r.reset(); });
    }
#endif
    auto last = prefilled;
    int emitted = 0, steps = 0, proposed = 0, accepted = 0;
    double draft_ms = 0;
    bool eog = false;
    const auto emit = [&](int32_t t) {
        if (ends(tk, t)) { eog = true; return false; }
        std::cout << lm.piece(t) << std::flush;
        last = Clock::now();
        return ++emitted < o.limit;
    };
    // Se propone mientras la probabilidad de acertar todo lo propuesto compense una fila más en el lote.
    // Con trazas de cuatro textos, entre 0,3 y 0,5 da casi lo mismo.
    constexpr float enough = .4f;
    bool more = emit(id);
    if (draft && more) draft->observe(lm.hidden(0));
    std::vector<int32_t> step, chosen;
    std::vector<Input> batch;
    std::vector<double> took(17);
    std::vector<int> times(17);
    while (more) {
        step.assign(1, id);
        const int64_t pos = lm.pos();
        if (draft) {
            const auto t = Clock::now();
            float all = 1;
            for (int i = 0, most = std::min(o.draft_max, o.limit - emitted - 1); i < most; ++i) {
                const auto g = draft->next(step.back(), pos);
                all *= g.p;
                if (all < enough) break;
                step.push_back(g.id);
            }
            draft_ms += ms(t, Clock::now());
        }
        const int n = int(step.size());
        batch.assign(n, {});
        for (int i = 0; i < n; ++i) batch[i].id = step[i];
        chosen.resize(n);
        const auto t = Clock::now();
        lm.eval(batch.data(), n, n);
        const int done = lm.choose(n, step.data() + 1, chosen.data());
        took[std::min(n, 16)] += ms(t, Clock::now());
        ++times[std::min(n, 16)];
        for (int i = 0; i < done && more; ++i) more = emit(id = chosen[i]);
        if (n > 1) { ++steps; proposed += n - 1; accepted += done - 1; }
        if (!lm.rewind(pos + done)) throw std::logic_error("No se pudieron retirar las propuestas rechazadas");
        if (draft && more) draft->observe(lm.hidden(done - 1));
    }
    std::cout << '\n';

    const double pre = ms(begin, prefilled), gen = ms(prefilled, last);
    std::cerr << "\nLIMELLM {\"motor\":\"propio\",\"backend\":\"";
#ifdef EDGE_NPU2
    std::cerr << (npu.npu_jobs ? "hybrid" : "cpu") << "\",\"npu_load_ms\":" << npu.load_ms << ",\"npu_jobs\":" << npu.npu_jobs
              << ",\"npu_failures\":" << npu.failed << ",\"npu_bytes\":" << npu.npu_bytes << ",";
#else
    std::cerr << "cpu\",";
#endif
    if (draft) std::cerr << "\"draft_max\":" << o.draft_max << ",\"draft_steps\":" << steps << ",\"draft_proposed\":" << proposed
                         << ",\"draft_accepted\":" << accepted << ",\"draft_ms\":" << draft_ms << ",";
    if (pictures) std::cerr << "\"images\":" << pictures->list.size() << ",\"image_tokens\":" << pictures->tokens
                            << ",\"image_read_ms\":" << pictures->read_ms << ",\"image_npu_jobs\":" << pictures->npu_jobs << ",";
    std::cerr << "\"batch_ms\":{";
    const char *sep = "";
    for (int i = 0; i < 17; ++i) if (times[i]) { std::cerr << sep << "\"" << i << "\":[" << times[i] << "," << took[i] / times[i] << "]"; sep = ","; }
    std::cerr << "},\"ctx\":" << o.ctx << ",\"threads\":" << o.threads << ",\"kv\":\"int8\",\"prompt_tokens\":" << total
              << ",\"generated_tokens\":" << emitted << ",\"needle_record_token\":" << needle_pos << ",\"stop\":\"" << (eog ? "eog" : "limit")
              << "\",\"setup_ms\":" << ms(start, ready) << ",\"prefill_ms\":" << pre
              << ",\"prefill_tps\":" << (pre > 0 ? double(total - cached) * 1000 / pre : 0)
              << ",\"generation_tps\":" << (gen > 0 ? std::to_string((emitted - 1) * 1000 / gen) : "null")
              << ",\"ttft_ms\":" << ms(start, prefilled) << ",\"kv_bytes\":" << lm.kv_bytes()
              << ",\"cached_tokens\":" << cached << ",\"kv_load_ms\":" << load_ms << ",\"kv_save_ms\":" << save_ms;
    if (head) std::cerr << ",\"head_passes\":" << head->passes << ",\"head_fallbacks\":" << head->fallbacks;
    std::cerr << ",\"peak_rss_kib\":" << peak_kib() << "}\n";
}
} // namespace edge::gemma4
