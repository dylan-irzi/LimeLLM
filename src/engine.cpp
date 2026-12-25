#include "policy.hpp"
#include "draft.hpp"
#ifdef EDGE_RKNN
#include "accelerator.hpp"
#include <exception>
#endif
#include "llama.h"
#include "llama-ext.h"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>
#include <sys/mman.h>
#ifdef EDGE_NPU2
#include "../backends/disk/stream.hpp"
void edge_disk_stream(edge::LayerStream *);
void edge_npu_kv_changed();
#endif

namespace edge {
namespace {
using Clock = std::chrono::steady_clock;
using Tokens = std::vector<llama_token>;
double ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end-start).count();
}

// Tras la carga los pesos viven en la copia reempaquetada (CPU_REPACK), así que las
// páginas del mapeo del GGUF solo duplicaban RAM. Son de solo lectura: si algo las
// necesita, el núcleo las vuelve a leer del archivo.
void release_mapped_file(const std::string &path) {
    std::ifstream maps("/proc/self/maps");
    std::string line;
    while (std::getline(maps, line)) {
        const auto tail = line.size() > path.size() ? line.size() - path.size() : 0;
        if (tail == 0 || line[tail-1] != ' ' || line.compare(tail, path.size(), path) != 0) continue;
        unsigned long start = 0, end = 0;
        if (std::sscanf(line.c_str(), "%lx-%lx", &start, &end) == 2)
            madvise(reinterpret_cast<void *>(start), end - start, MADV_DONTNEED);
    }
}

struct Backend {
    Backend() {
        llama_log_set([](ggml_log_level level, const char *text, void *) {
            if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR)
                std::fputs(text, stderr);
        }, nullptr);
        llama_backend_init();
    }
    ~Backend() { llama_backend_free(); }
};

void validate(const llama_model *m, int ctx) {
    auto meta = [m](const char *key) {
        char buf[80]{};
        llama_model_meta_val_str(m, key, buf, sizeof buf);
        return std::string(buf);
    };
    if (meta("general.architecture") != "gemma4" || llama_model_n_layer(m) != 35 ||
        llama_model_n_layer_swa(m) != 28 || llama_model_n_swa(m) != 512 ||
        llama_model_n_head_kv(m) != 1 || llama_model_n_head(m) != 8 ||
        meta("gemma4.attention.shared_kv_layers") != "20" ||
        meta("gemma4.attention.key_length_swa") != "256" ||
        meta("gemma4.attention.key_length") != "512" ||
        meta("gemma4.embedding_length_per_layer_input") != "256")
        throw std::runtime_error("Se requiere un GGUF de texto compatible con Gemma 4 E2B");
    if (ctx > llama_model_n_ctx_train(m))
        throw std::runtime_error("Contexto superior al nativo del GGUF");
}

Tokens encode(const llama_vocab *v, const std::string &s, bool special = false) {
    if (s.size() > size_t(INT32_MAX)) throw std::runtime_error("Entrada demasiado grande");
    int n = llama_tokenize(v, s.data(), s.size(), nullptr, 0, false, special);
    if (n >= 0 || n == INT32_MIN) throw std::runtime_error("No se pudo tokenizar");
    Tokens out(-n);
    if (llama_tokenize(v, s.data(), s.size(), out.data(), -n, false, special) != -n)
        throw std::runtime_error("Tokenización incompleta");
    return out;
}

void append(Tokens &a, const Tokens &b) { a.insert(a.end(), b.begin(), b.end()); }

// Una sola petición de texto. Separar delimitadores y contenido impide interpretar
// marcadores escritos por el usuario como instrucciones de control del chat.
// doc: tokens iniciales que no dependen de la pregunta.
Tokens prepare(const llama_vocab *v, const Options &o, int &needle_pos, int &doc) {
    const auto bos = llama_vocab_bos(v);
    if (bos == LLAMA_TOKEN_NULL || encode(v, "<|turn>", true).size() != 1 ||
        encode(v, "<turn|>", true).size() != 1)
        throw std::runtime_error("Faltan marcadores de Gemma 4");
    Tokens out{bos};
    append(out, encode(v, "<|turn>user\n", true));
    auto tail = encode(v, "<turn|>\n<|turn>model\n", true);
    if (o.depth < 0) {
        append(out, encode(v, o.prompt));
        doc = int(out.size());
        if (!o.question.empty()) append(out, encode(v, "\n" + o.question));
    } else {
        append(out, encode(v, "Lee el registro y localiza la clave de Faro.\n"));
        const auto record = encode(v, "\nLa clave de Faro es " + o.needle + ".\n");
        const auto query = encode(v, "\n" + (o.question.empty() ? std::string("¿Cuál es la clave de Faro? Responde solo con sus seis dígitos.") : o.question));
        // Con --kv-cache el documento no puede depender de la longitud de la pregunta.
        const int asked = o.cache.empty() ? int(query.size()) : 64;
        const int room = o.ctx - o.limit - asked - int(out.size()+tail.size()+record.size());
        if (room < 0) throw std::runtime_error("Espacio insuficiente para la prueba");
        Tokens filler;
        for (int i = 0; int(filler.size()) < room; ++i) {
            append(filler, encode(v, "Registro " + std::to_string(i) +
                ". La clave de Puerto es " + std::to_string(100000 + i) + ".\n"));
        }
        const int split = room * o.depth / 100;
        out.insert(out.end(), filler.begin(), filler.begin()+split);
        needle_pos = int(out.size());
        append(out, record);
        out.insert(out.end(), filler.begin()+split, filler.begin()+room);
        doc = int(out.size());
        append(out, query);
    }
    append(out, tail);
    check_length(out.size(), o.limit, o.ctx);
    return out;
}

// No hay cambio de ventana global ni reconstrucción de posiciones.
void evaluate(llama_context *ctx, llama_batch_ext *batch,
              const llama_token *ids, int pos, int count, bool logits, bool all = false) {
    llama_batch_ext_clear(batch);
    for (int i = 0; i < count; ++i) {
        const int ix = llama_batch_ext_add_token(batch, 0, ids[i]);
        const llama_pos absolute = pos+i;
        if (ix < 0 || !llama_batch_ext_set_pos(batch, ix, &absolute) ||
            (all && !llama_batch_ext_set_output_logits(batch, ix, true)))
            throw std::runtime_error("No se pudo incluir el token en el lote");
    }
    if (logits && !all && !llama_batch_ext_set_output_logits(batch, count-1, true))
        throw std::runtime_error("No se pudieron solicitar logits");
    const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    if (rc) throw std::runtime_error("llama_process falló en posición " +
                                    std::to_string(pos) + " con código " + std::to_string(rc));
}

std::string piece(const llama_vocab *v, llama_token id) {
    std::string s(128, '\0');
    int n = llama_token_to_piece(v, id, s.data(), s.size(), 0, false);
    if (n < 0) {
        s.resize(-n);
        n = llama_token_to_piece(v, id, s.data(), s.size(), 0, false);
    }
    if (n < 0) throw std::runtime_error("No se pudo decodificar el token");
    s.resize(n);
    return s;
}
} // namespace

void generate(const Options &asked) {
    Options o = asked;
    o.draft = find_draft(asked);
    const auto start = Clock::now();
    Backend runtime;
    const auto available = llama_get_memory_available();
    const auto weights = std::filesystem::file_size(o.model);
    if (o.backend == "auto") try { check_memory(available, weights, o); } catch (const std::exception &) {
        std::fputs("edgecore: sin RAM para la NPU, sigue en CPU\n", stderr);
        o.backend = "cpu";
    }
    check_memory(available, weights, o);

    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    if (o.disk) mp.use_extra_bufts = false;     // sin copia reempaquetada en RAM
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(o.model.c_str(), mp), llama_model_free);
    if (!model) throw std::runtime_error("No se pudo cargar el GGUF");
    if (!o.disk) release_mapped_file(o.model);   // con --disk las páginas son la fuente de la lectura por capas
    validate(model.get(), o.ctx);
    const auto *vocab = llama_model_get_vocab(model.get());
    int needle_pos = -1, doc = 0;
    auto ids = prepare(vocab, o, needle_pos, doc);
    // KV del documento en disco. La primera cifra identifica el modelo.
    int cached = 0;
    double load_ms = 0, save_ms = 0;
    Tokens stored;
    if (!o.cache.empty()) {
        stored.push_back(llama_token(std::filesystem::file_size(o.model) % 0x7fffffff));
        stored.insert(stored.end(), ids.begin(), ids.begin()+doc);
        std::ifstream f(o.cache, std::ios::binary);
        uint32_t head[3]{};
        Tokens had(stored.size());
        if (f.read(reinterpret_cast<char*>(head), sizeof head) && head[2] == stored.size() &&
            f.read(reinterpret_cast<char*>(had.data()), had.size()*sizeof(llama_token)) && had == stored) cached = doc;
    }
#ifdef EDGE_RKNN
    const bool automatic = o.backend=="auto";
    const bool enabled = o.backend!="cpu" && ids.size()-cached>=size_t(o.block)*(automatic?4:1);
    Accelerator accel(o.model,o.block,enabled ? o.npu_mib*MiB : 0,automatic);
#endif

    auto cp = llama_context_default_params();
    cp.n_ctx = o.ctx;
    cp.n_batch = cp.n_ubatch = o.block;
    cp.n_seq_max = 1;
    cp.n_outputs_max = o.draft.empty() ? 1 : o.draft_max + 1;
    cp.n_threads = cp.n_threads_batch = o.threads;
    cp.swa_full = cp.offload_kqv = cp.op_offload = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = o.kv == KV::q8 ? GGML_TYPE_Q8_0 :
                            o.kv == KV::q4 ? GGML_TYPE_Q4_0 : GGML_TYPE_F16;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx || llama_n_ctx_seq(ctx.get()) < unsigned(o.ctx))
        throw std::runtime_error("El backend no pudo reservar el contexto solicitado");

    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    if (!batch) throw std::runtime_error("Fallo al inicializar la inferencia");

#ifdef EDGE_NPU2
    std::unique_ptr<LayerStream> stream;
    if (o.disk) { stream = std::make_unique<LayerStream>(o.model); edge_disk_stream(stream.get()); }
    struct Unhook { ~Unhook() { edge_disk_stream(nullptr); } } unhook;
#endif
    std::unique_ptr<Draft> draft;
    if (!o.draft.empty()) {
        try { draft = std::make_unique<Draft>(o.draft, ctx.get(), cp); }
        catch (const std::exception &e) {
            if (asked.draft != "auto") throw;
            std::cerr << "edgecore: " << e.what() << ". Sigue sin borrador.\n";
        }
        const char *v = std::getenv("EDGE_DRAFT_SURE");
        if (draft && v) draft->sure = std::atof(v);
    }
    const auto ready = Clock::now();
    if (cached) {
        size_t n = 0;
        Tokens had(stored.size());
        if (!llama_state_seq_load_file(ctx.get(), o.cache.c_str(), 0, had.data(), had.size(), &n) || n != stored.size())
            throw std::runtime_error("No se pudo restaurar " + o.cache + ". Bórralo para regenerarlo.");
#ifdef EDGE_NPU2
        edge_npu_kv_changed();
#endif
        load_ms = ms(ready, Clock::now());
    }
#ifdef EDGE_RKNN
    struct Input {
        llama_context *ctx;
        llama_batch_ext *batch;
        const Tokens &ids;
        std::exception_ptr error;
        int base;
    } input{ctx.get(),batch.get(),ids,{},cached};
    auto prefill = [&](int to) {
      const int total = to-input.base;
      int done=edge_prefill(&input,total,o.block,[](void *data,int at,int n){
        auto &in=*static_cast<Input*>(data);
        at+=in.base;
        try {
            evaluate(in.ctx,in.batch,in.ids.data()+at,at,n,at+n==int(in.ids.size()));
            return true;
        } catch(...) {
            in.error=std::current_exception();
            return false;
        }
    });
      if(input.error) std::rethrow_exception(input.error);
      if(done!=total) throw std::runtime_error("Prefill incompleto");
      input.base=to;
    };
    if (!o.cache.empty() && !cached) {
        prefill(doc);
        const auto t = Clock::now();
        // Archivo temporal y cambio de nombre: un corte no deja una KV a medias.
        const auto part = o.cache + ".tmp";
        if (!llama_state_seq_save_file(ctx.get(), part.c_str(), 0, stored.data(), stored.size()))
            throw std::runtime_error("No se pudo guardar " + o.cache);
        std::filesystem::rename(part, o.cache);
        save_ms = ms(t, Clock::now());
    }
    prefill(int(ids.size()));
    int pos=int(ids.size());
#else
    int pos = 0;
    while (pos < int(ids.size())) {
        int n = std::min(o.block, int(ids.size())-pos);
        evaluate(ctx.get(), batch.get(), ids.data()+pos, pos, n, pos+n == int(ids.size()));
        pos += n;
    }
#endif
    llama_synchronize(ctx.get());
    const auto prefetched = Clock::now();
    auto first = prefetched, last = prefetched;
    int emitted = 0;
    bool eog = false;
    // Devuelve false cuando hay que parar.
    auto emit = [&](llama_token id) {
        if (llama_vocab_is_eog(vocab, id)) { eog = true; return false; }
        std::cout << piece(vocab, id) << std::flush;
        last = Clock::now();
        if (emitted == 0) first = last;
        return ++emitted < o.limit;
    };
    auto id = pick(ctx.get(), -1);
    bool more = emit(id);
    if (draft && more) draft->observe(-1);
    Tokens step;
    while (more) {
        // El último token emitido y las propuestas se evalúan en un solo lote.
        step.assign(1, id);
        if (draft) draft->propose(id, pos, std::min(o.draft_max, o.limit-emitted-1), step);
        const int n = int(step.size())-1;
        evaluate(ctx.get(), batch.get(), step.data(), pos, n+1, true, true);
        int good = 0;
        for (;; ++good) {
            id = pick(ctx.get(), good);
            more = emit(id);
            if (!more || good == n || id != step[good+1]) break;
        }
        pos += good+1;
        if (n) {
            ++draft->steps;
            draft->accepted += good;
            if (!llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, pos, -1))
                throw std::runtime_error("No se pudieron retirar las propuestas rechazadas");
        }
        if (draft && more) draft->observe(good);
    }
    std::cout << '\n';
    size_t kv = 0, compute = 0;
    for (const auto &entry : llama_get_memory_breakdown(ctx.get())) {
        kv += entry.second.context;
        compute += entry.second.compute;
    }
    const auto pre = ms(ready, prefetched);
    const auto gen = ms(first, last);
    std::cerr << "\nEDGECORE {";
#ifdef EDGE_RKNN
    const auto s=accel.stats();
    std::cerr << "\"backend\":\"" << (s.used ? "hybrid" : "cpu")
              << "\",\"requested\":\"" << o.backend << "\",\"npu_used\":" << s.used
              << ",\"npu_checks\":" << s.checked << ",\"npu_failures\":" << s.failed
              << ",\"npu_io_bytes\":" << s.bytes << ",\"npu_setup_us\":" << s.prepare_us
              << ",\"cpu_check_us\":" << s.cpu_check_us << ",\"npu_check_us\":" << s.npu_check_us
              << ",\"npu_warm_us\":" << s.warm_us << ",\"max_relative_l2\":" << s.worst_error << ",";
#else
    std::cerr << "\"backend\":\"cpu\",";
#endif
    if (draft) std::cerr << "\"draft_max\":" << o.draft_max << ",\"draft_steps\":" << draft->steps
                         << ",\"draft_proposed\":" << draft->proposed << ",\"draft_accepted\":" << draft->accepted
                         << ",\"draft_ms\":" << draft->ms << ",";
    std::cerr << "\"llama_rev\":\"" << LLAMA_REV
              << "\",\"ctx\":" << o.ctx << ",\"allocated_ctx\":" << llama_n_ctx_seq(ctx.get())
              << ",\"block\":" << o.block << ",\"threads\":" << o.threads
              << ",\"kv\":\"" << ggml_type_name(cp.type_k)
              << "\",\"prompt_tokens\":" << ids.size() << ",\"generated_tokens\":" << emitted
              << ",\"needle_record_token\":" << needle_pos << ",\"evaluated_tokens\":" << pos
              << ",\"stop\":\"" << (eog ? "eog" : "limit") << "\",\"setup_ms\":" << ms(start, ready)
              << ",\"prefill_ms\":" << pre << ",\"prefill_tps\":" << (pre > 0 ? ids.size()*1000/pre : 0)
              << ",\"generation_tps\":" << (gen > 0 ? std::to_string((emitted-1)*1000/gen) : "null")
              << ",\"ttft_ms\":" << (emitted ? std::to_string(ms(start, first)) : "null")
              << ",\"kv_estimated_bytes\":" << kv_bytes(o.ctx, o.block, o.kv)
              << ",\"kv_with_aux_bytes\":" << kv << ",\"compute_bytes\":" << compute
              << ",\"available_before_bytes\":" << available
              << ",\"cached_tokens\":" << cached << ",\"kv_load_ms\":" << load_ms << ",\"kv_save_ms\":" << save_ms
#ifdef EDGE_NPU2
              << (stream ? ",\"disk_bytes\":" + std::to_string(stream->bytes) + ",\"disk_wait_ms\":" + std::to_string(stream->wait_us/1000) +
                           ",\"disk_swaps\":" + std::to_string(stream->swaps) + ",\"disk_rss_kib\":" + std::to_string(stream->peak_kib) : "")
#endif
              << ",\"peak_rss_kib\":" << peak_kib() << "}\n";
}
} // namespace edge
