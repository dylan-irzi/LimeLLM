#include "policy.hpp"
#include "draft.hpp"
#include "picture.hpp"
#ifdef EDGE_RKNN
#include "accelerator.hpp"
#include <exception>
#endif
#include "runtime.hpp"
#include "llama-ext.h"
#include "ggml-backend.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <cstdio>
#include <future>
#include <memory>
#include <string>
#include <vector>
#ifdef EDGE_NPU2
#include "../backends/disk/stream.hpp"
void edge_disk_stream(edge::LayerStream *);
void edge_npu_kv_changed();
void edge_npu_release();
#include "../backends/rknn/fast_head.hpp"
void edge_fast_head(edge::FastHead *);
#endif

namespace edge {
namespace {
using Tokens = std::vector<llama_token>;

void validate(const llama_model *m, int ctx) {
    auto meta = [m](const char *key) { return edge::meta(m, key); };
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
// Las filas de las imágenes van en su sitio con los identificadores -2, -3...
Tokens prepare(const llama_vocab *v, const Options &o, const Pictures *pictures, int &needle_pos, int &doc) {
    const auto bos = llama_vocab_bos(v);
    if (bos == LLAMA_TOKEN_NULL || encode(v, "<|turn>", true).size() != 1 ||
        encode(v, "<turn|>", true).size() != 1)
        throw std::runtime_error("Faltan marcadores de Gemma 4");
    Tokens out{bos};
    std::string lead;
    if (!pictures) append(out, encode(v, "<|turn>user\n", true));
    else {
        // Como la plantilla del modelo: cada imagen entre dos saltos de línea, y después el texto.
        if (encode(v, "<|image>", true).size() != 1 || encode(v, "<image|>", true).size() != 1) throw std::runtime_error("El GGUF no tiene los marcadores de imagen de Gemma 4");
        std::string before = "<|turn>user\n\n\n<|image>";
        int row = 0;
        for (const auto &p : pictures->list) {
            append(out, encode(v, before, true));
            for (int i = 0; i < p.tokens; ++i) out.push_back(-2 - row++);
            before = "<image|>\n\n\n\n<|image>";
        }
        append(out, encode(v, "<image|>", true));
        lead = "\n\n";
    }
    auto tail = encode(v, "<turn|>\n<|turn>model\n", true);
    if (o.depth < 0) {
        if (!o.prompt.empty()) { append(out, encode(v, lead + o.prompt)); lead = "\n"; }
        else if (lead.empty()) lead = "\n";
        doc = int(out.size());
        if (!o.question.empty()) append(out, encode(v, lead + o.question));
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
void evaluate(llama_context *ctx, llama_batch_ext *batch, const Pictures *pictures,
              const llama_token *ids, int pos, int count, bool logits, bool all = false) {
    llama_batch_ext_clear(batch);
    for (int i = 0; i < count; ++i) {
        const int ix = ids[i] < -1 ? llama_batch_ext_add_embd(batch, 0, {pictures->row(-2 - ids[i]), 1, Pictures::kWidth})
                                   : llama_batch_ext_add_token(batch, 0, ids[i]);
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
        std::fputs("limellm: sin RAM para la NPU, sigue en CPU\n", stderr);
        o.backend = "cpu";
    }
    check_memory(available, weights, o);

    // Las imágenes se leen mientras se carga el modelo de texto, salvo que falte RAM para ambos. Con
    // una KV guardada quizá no haga falta leerlas.
    std::unique_ptr<Pictures> pictures;
    std::future<void> looking;
    double image_wait = 0;
    const auto look = [&] { const auto t = Clock::now(); looking.get(); image_wait = ms(t, Clock::now()); };
    if (!o.images.empty()) {
        pictures = std::make_unique<Pictures>(o);
        const bool later = !o.cache.empty() && std::filesystem::exists(o.cache);
        const auto reserve = o.reserve_mib * MiB, both = weights + kv_bytes(o.ctx, o.block, o.kv) + reserve + 600 * MiB;
        looking = std::async(later ? std::launch::deferred : std::launch::async, [&, room = available ? std::max(available, reserve + 1) - reserve : 0] { pictures->read(room); });
        if (!later && available && available < both) look();
    }

    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    if (o.disk) mp.use_extra_bufts = false;     // sin copia reempaquetada en RAM
#ifdef EDGE_NPU2
    // Con la cabeza rápida sobra la copia reempaquetada de la matriz de salida (408 MiB):
    // las filas de los candidatos se leen del mapeo del GGUF.
    struct Unhead { ~Unhead() { edge_fast_head(nullptr); } };
    std::unique_ptr<FastHead> head;
    if (const auto file = find_head(o); !file.empty()) {
        try {
            head = std::make_unique<FastHead>(file);
            if (head->model_bytes() != weights) throw std::runtime_error("La cabeza rápida no corresponde a este GGUF");
            if (const char *v = std::getenv("EDGE_HEAD_Z")) head->z = std::atof(v);    // diagnóstico
            edge_fast_head(head.get());
        } catch (const std::exception &e) {
            head.reset();
            if (o.head != "auto") throw;
            std::cerr << "limellm: " << e.what() << ". Sigue con la matriz completa.\n";
        }
    }
    Unhead unhead;
    const llama_model_tensor_buft_override plain[] = {{"^token_embd\\.weight$", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
    if (head) mp.tensor_buft_overrides = plain;
#endif
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(o.model.c_str(), mp), llama_model_free);
    if (!model) throw std::runtime_error("No se pudo cargar el GGUF");
    if (!o.disk) release_mapped_file(o.model);   // con --disk las páginas son la fuente de la lectura por capas
    validate(model.get(), o.ctx);
    const auto *vocab = llama_model_get_vocab(model.get());
    int needle_pos = -1, doc = 0;
    auto ids = prepare(vocab, o, pictures.get(), needle_pos, doc);
    // KV del documento en disco. La primera cifra identifica el modelo.
    int cached = 0;
    double load_ms = 0, save_ms = 0;
    Tokens stored;
    if (!o.cache.empty()) {
        stored.push_back(llama_token(std::filesystem::file_size(o.model) % 0x7fffffff));
        if (pictures) for (const auto &p : pictures->list) for (int i = 0; i < 64; i += 31) stored.push_back(llama_token(p.mark >> i & 0x7fffffff));
        stored.insert(stored.end(), ids.begin(), ids.begin()+doc);
        std::ifstream f(o.cache, std::ios::binary);
        uint32_t head[3]{};
        Tokens had(stored.size());
        if (f.read(reinterpret_cast<char*>(head), sizeof head) && head[2] == stored.size() &&
            f.read(reinterpret_cast<char*>(had.data()), had.size()*sizeof(llama_token)) && had == stored) cached = doc;
    }
    if (looking.valid() && !cached) look();         // antes de que el texto ocupe la NPU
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
            std::cerr << "limellm: " << e.what() << ". Sigue sin borrador.\n";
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
        const Pictures *pictures;
        const Tokens &ids;
        std::exception_ptr error;
        int base;
    } input{ctx.get(),batch.get(),pictures.get(),ids,{},cached};
    auto prefill = [&](int to) {
      const int total = to-input.base;
      int done=edge_prefill(&input,total,o.block,[](void *data,int at,int n){
        auto &in=*static_cast<Input*>(data);
        at+=in.base;
        try {
            evaluate(in.ctx,in.batch,in.pictures,in.ids.data()+at,at,n,at+n==int(in.ids.size()));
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
        evaluate(ctx.get(), batch.get(), pictures.get(), ids.data()+pos, pos, n, pos+n == int(ids.size()));
        pos += n;
    }
#endif
    llama_synchronize(ctx.get());
    const auto prefetched = Clock::now();
#ifdef EDGE_NPU2
    edge_npu_release();     // genera la CPU: la copia de los pesos en la NPU (unos 620 MiB) ya no hace falta
#endif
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
#ifdef EDGE_NPU2
        if (head) head->expect.assign(step.begin()+1, step.end());
#endif
        evaluate(ctx.get(), batch.get(), nullptr, step.data(), pos, n+1, true, true);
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
    std::cerr << "\nLIMELLM {";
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
    if (pictures) std::cerr << "\"images\":" << pictures->list.size() << ",\"image_tokens\":" << pictures->tokens
                            << ",\"image_open_ms\":" << pictures->open_ms << ",\"image_load_ms\":" << pictures->load_ms
                            << ",\"image_read_ms\":" << pictures->read_ms << ",\"image_wait_ms\":" << image_wait
                            << ",\"image_npu_jobs\":" << pictures->npu_jobs << ",\"image_npu_failed\":" << pictures->npu_failed << ",";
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
              << ",\"rss_kib\":" << LayerStream::rss_kib()
              << (head ? ",\"head_passes\":" + std::to_string(head->passes) + ",\"head_fallbacks\":" + std::to_string(head->fallbacks) +
                         ",\"head_refined\":" + std::to_string(head->refined) : "")
              << (stream ? ",\"disk_bytes\":" + std::to_string(stream->bytes) + ",\"disk_wait_ms\":" + std::to_string(stream->wait_us/1000) +
                           ",\"disk_swaps\":" + std::to_string(stream->swaps) + ",\"disk_rss_kib\":" + std::to_string(stream->peak_kib) : "")
#endif
              << ",\"peak_rss_kib\":" << peak_kib() << "}\n";
}
} // namespace edge
