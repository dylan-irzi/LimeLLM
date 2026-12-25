// SenseNova-Decision: una sola lectura del texto por pregunta y probabilidades de cada
// opción o la caja de un objeto en una imagen. No genera texto. El modelo se ejecuta con
// src/qwen35/model.hpp y las imágenes con src/qwen35/vision.hpp; de llama.cpp solo se usan el
// tokenizador, los metadatos y el descodificador de PNG y JPEG.
#include "decision.hpp"
#include "image.hpp"
#include "policy.hpp"
#include "qwen35/model.hpp"
#include "qwen35/vision.hpp"
#include "runtime.hpp"
#include "llama-ext.h"
#include <iostream>
#include <iterator>
#include <memory>

namespace edge {
namespace {
using decision::json;

class Judge {
public:
    explicit Judge(const Options &o) : o(o) {
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.vocab_only = true;
        words.reset(llama_model_load_from_file(o.model.c_str(), mp));
        if (!words) throw std::runtime_error("No se pudo cargar el GGUF");
        const auto *m = words.get();
        const auto *source = llama_model_chat_template(m, "systemone");
        if (meta(m, "general.architecture") != "qwen35" || meta(m, "qwen35.decision.type") != "sensenova-decision" || !source)
            throw std::runtime_error("Se requiere un GGUF de SenseNova-Decision");
        for (int i = 0; i < llama_model_meta_count(m); ++i) {
            char key[128]{};
            llama_model_meta_key_by_index(m, i, key, sizeof key);
            if (!std::string(key).rfind("qwen35.decision.temperature.", 0) || !std::string(key).rfind("qwen35.decision.score_bias.", 0))
                throw std::runtime_error("Este GGUF trae una calibración que el motor no aplica");
        }
        form = std::make_unique<decision::Template>(source);
        release_mapped_file(o.model);
        const uint64_t npu = o.backend == "cpu" ? 0 : o.npu_mib * MiB;
        const auto room = [&] {
            const uint64_t free = llama_get_memory_available(), reserve = o.reserve_mib * MiB;
            return free ? std::max<uint64_t>(free, reserve + 1) - reserve : 0;
        };
        model = std::make_unique<qwen35::Model>(o.model, o.threads, npu, o.ctx, room());
        if (o.mmproj.empty()) return;
        const int most = std::min(limit(), o.ctx);
        vision = std::make_unique<qwen35::Vision>(o.mmproj, o.threads, npu, most, model->width(), room());
        pad = tokens("<|image_pad|>").at(0);
    }

    json ask(const json &body) {
        const auto request = decision::parse(body, model->labels.size());
        if (!request.images.empty() && !vision) throw std::invalid_argument("Para leer imágenes hace falta --mmproj con el archivo mmproj del modelo");
        // Antes de calcular nada: tamaño de cada imagen y de cada pregunta.
        std::vector<Picture> pictures;
        for (const auto &i : request.images) pictures.push_back(open(i));
        struct Text { std::vector<llama_token> ids; std::vector<qwen35::Picture> at; std::vector<int> from; };
        std::vector<Text> texts;
        for (const auto &q : request.questions) {
            const auto prompt = form->render(request, q, model->labels);
            Text t;
            size_t next = 0;
            for (const auto id : tokens(prompt.text)) {
                if (id != pad || !vision) { t.ids.push_back(id); continue; }
                const int from = prompt.images.at(next++);
                const auto &p = pictures[from];
                t.at.push_back({int(t.ids.size()), p.w, p.h, nullptr});
                t.from.push_back(from);
                t.ids.insert(t.ids.end(), size_t(p.w) * p.h, pad);
            }
            if (next != prompt.images.size()) throw std::runtime_error("Las imágenes no coinciden con el texto");
            if (t.ids.size() > size_t(o.ctx))
                throw std::invalid_argument("questions." + q.id + ": ocupa " + std::to_string(t.ids.size()) + " tokens y --ctx es " + std::to_string(o.ctx) + (t.at.empty() ? "" : ". Con --image-tokens las imágenes ocupan menos"));
            for (const int from : t.from) pictures[from].needed = true;
            texts.push_back(std::move(t));
        }
        for (auto &p : pictures) if (p.needed) look(p);
        json answers = json::object();
        size_t total = 0;
        for (size_t i = 0; i < texts.size(); ++i) {
            auto &t = texts[i];
            for (size_t j = 0; j < t.at.size(); ++j) t.at[j].rows = pictures[t.from[j]].rows.data();
            const auto &q = request.questions[i];
            const auto start = Clock::now();
            const float *y = model->read(t.ids, t.at, q.locate());
            read_ms += ms(start, Clock::now());
            answers[q.id] = decision::answer(q, y);
            total += t.ids.size();
        }
        asked += texts.size();
        evaluated += total;
        return {{"model", "SenseNova-Decision"}, {"answers", answers}, {"usage", {{"input_tokens", total}, {"output_tokens", 0}}}};
    }

    void report(std::ostream &out) const {
        auto s = model->stats();
        if (vision) {
            const auto v = vision->stats();
            s.npu_bytes += v.npu_bytes; s.cpu_bytes += v.cpu_bytes; s.npu_jobs += v.npu_jobs; s.cpu_jobs += v.cpu_jobs;
            s.checked += v.checked; s.failed += v.failed; s.npu_ms += v.npu_ms; s.idle_ms += v.idle_ms; s.load_ms += v.load_ms;
        }
        out << "\nLIMELLM {\"backend\":\"" << (s.npu_jobs ? "npu+cpu" : "cpu") << "\",\"questions\":" << asked << ",\"prompt_tokens\":" << evaluated
            << ",\"load_ms\":" << s.load_ms << ",\"read_ms\":" << read_ms << ",\"read_tps\":" << (read_ms > 0 ? evaluated * 1000 / read_ms : 0)
            << ",\"images\":" << seen << ",\"image_tokens\":" << image_tokens << ",\"image_ms\":" << look_ms
            << ",\"npu_bytes\":" << s.npu_bytes << ",\"cpu_weight_bytes\":" << s.cpu_bytes << ",\"peak_rss_kib\":" << peak_kib()
            << ",\"npu_jobs\":" << s.npu_jobs << ",\"cpu_jobs\":" << s.cpu_jobs << ",\"npu_checked\":" << s.checked << ",\"npu_failed\":" << s.failed
            << ",\"npu_ms\":" << s.npu_ms << ",\"cpu_idle_thread_ms\":" << s.idle_ms << "}\n";
    }

private:
    std::vector<llama_token> tokens(const std::string &s) const {
        const auto *v = llama_model_get_vocab(words.get());
        const int n = -llama_tokenize(v, s.data(), s.size(), nullptr, 0, false, true);
        std::vector<llama_token> ids(std::max(n, 0));
        if (n <= 0 || llama_tokenize(v, s.data(), s.size(), ids.data(), n, false, true) != n) throw std::runtime_error("No se pudo tokenizar");
        return ids;
    }

    // Imagen de una petición: el archivo, los tokens que ocupa y su lectura.
    struct Picture { std::string file; int w = 0, h = 0; bool needed = false; std::vector<float> rows; };
    int limit() const { return o.image_tokens ? o.image_tokens : 1600; }        // tokens por imagen
    Picture open(const decision::Image &i) const {
        Picture p;
        p.file = i.path ? image::load(i.data) : i.data;
        constexpr int side = qwen35::Vision::kToken;
        const auto size = image::size(p.file);
        const auto fit = image::fit(size.first, size.second, side, vision->least, std::min(vision->most, limit() * side * side));
        p.w = fit.first / side;
        p.h = fit.second / side;
        return p;
    }
    void look(Picture &p) {
        const auto start = Clock::now();
        constexpr int side = qwen35::Vision::kToken;
        const auto rgb = image::resize(image::decode(p.file), p.w * side, p.h * side);
        p.rows.resize(size_t(p.w) * p.h * model->width());
        vision->read(rgb.data.data(), rgb.width, rgb.height, p.rows.data());
        ++seen;
        image_tokens += size_t(p.w) * p.h;
        look_ms += ms(start, Clock::now());
    }

    template <auto F> struct Free { template <class T> void operator()(T *p) const { F(p); } };
    Options o;
    std::unique_ptr<llama_model, Free<llama_model_free>> words;
    std::unique_ptr<qwen35::Model> model;
    std::unique_ptr<qwen35::Vision> vision;         // solo con --mmproj
    llama_token pad = -1;
    std::unique_ptr<decision::Template> form;
    size_t asked = 0, evaluated = 0, seen = 0, image_tokens = 0;
    double read_ms = 0, look_ms = 0;
};
} // namespace

void decide(const Options &o) {
    Backend runtime;
    Judge judge(o);
    if (o.request != "-") {
        std::ifstream f(o.request, std::ios::binary);
        if (!f) throw std::runtime_error("No se pudo abrir " + o.request);
        std::cout << judge.ask(json::parse(std::string(std::istreambuf_iterator<char>(f), {}))).dump(2) << '\n';
    } else {
        // Servicio: una petición JSON por línea y una respuesta por línea. Un error no lo detiene.
        for (std::string line; std::getline(std::cin, line);) {
            if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
            try { std::cout << judge.ask(json::parse(line)).dump() << std::endl; }
            catch (const std::exception &e) { std::cout << json{{"error", e.what()}}.dump(-1, ' ', false, json::error_handler_t::replace) << std::endl; }
        }
    }
    judge.report(std::cerr);
}
} // namespace edge
