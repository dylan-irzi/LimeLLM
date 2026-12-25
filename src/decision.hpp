// Formato de SenseNova-Decision: petición JSON, texto que lee el modelo y respuesta.
// Sin llama.cpp, para poder probarlo aparte. Reproduce el programa oficial
// (github.com/OpenSenseNova/SenseNova-Decision, server-decision.cpp y structured.py) para texto
// e imágenes fijas.
#pragma once
#include <algorithm>
#include <cmath>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace edge::decision {
using json = nlohmann::ordered_json;    // el orden de las opciones forma parte del texto

struct Option { std::string key; json description; };
struct Question {
    std::string id, type;
    json instructions, criteria;                    // criteria: como llegó, para la respuesta
    std::vector<Option> options;
    bool locate() const { return type == "box" || type == "bbox"; }
};
// Imagen de la petición: el contenido del archivo o la ruta donde está.
struct Image { std::string data; bool path = false; };
struct Request { json state; std::vector<Question> questions; std::vector<Image> images; };
// Texto que lee el modelo. Por cada image_pad que contiene, el número de su imagen.
struct Prompt { std::string text; std::vector<int> images; };

[[noreturn]] inline void bad(const std::string &what) { throw std::invalid_argument(what); }
inline bool textual(const json &v) { return v.is_string() || v.is_object() || v.is_array(); }
inline void swap_all(std::string &s, const std::string &from, const std::string &to) {
    for (size_t at = 0; (at = s.find(from, at)) != std::string::npos; at += to.size()) s.replace(at, from.size(), to);
}

// Dentro de la petición, una imagen es su número entre dos kMark, un código que Unicode reserva
// para uso interno. Los que traiga el texto del usuario se quitan antes.
inline const std::string kMark = "\xef\xb7\x90";
inline std::string mark(size_t image) { return kMark + std::to_string(image) + kMark; }

inline std::string unbase64(const std::string &s) {
    std::string out;
    uint32_t bits = 0;
    int have = 0;
    const size_t end = s.size() - (s.size() > 1 && s[s.size() - 1] == '=') - (s.size() > 1 && s[s.size() - 2] == '=');
    if (s.empty() || s.size() % 4) bad("Imagen en base64 incompleta");
    out.reserve(end * 3 / 4);
    for (size_t i = 0; i < end; ++i) {
        const char c = s[i];
        const int v = c >= 'A' && c <= 'Z' ? c - 'A' : c >= 'a' && c <= 'z' ? c - 'a' + 26 : c >= '0' && c <= '9' ? c - '0' + 52 : c == '+' ? 62 : c == '/' ? 63 : -1;
        if (v < 0) bad("Imagen en base64 no válida");
        bits = bits << 6 | uint32_t(v);
        if ((have += 6) >= 8) { have -= 8; out += char(bits >> have & 255); }
    }
    return out;
}

// Cambia en los textos de value los nombres de las imágenes por su marca. Las claves no cambian.
inline json expand(const json &value, const std::vector<std::string> &names, std::vector<char> &used, int depth = 0) {
    if (depth > 64) bad("Hay más de 64 niveles anidados");
    const auto clean = [](std::string s) { swap_all(s, kMark, " "); return s; };
    if (value.is_object()) {
        json out = json::object();
        for (const auto &[k, v] : value.items()) out[clean(k)] = expand(v, names, used, depth + 1);
        return out;
    }
    if (value.is_array()) {
        json out = json::array();
        for (const auto &v : value) out.push_back(expand(v, names, used, depth + 1));
        return out;
    }
    if (!value.is_string()) return value;
    const auto text = clean(value.get<std::string>());
    std::string out;
    for (size_t i = 0; i < text.size();) {
        size_t best = names.size();                 // el nombre más largo que empieza aquí
        for (size_t n = 0; n < names.size(); ++n)
            if ((best == names.size() || names[n].size() > names[best].size()) && !text.compare(i, names[n].size(), names[n])) best = n;
        if (best == names.size()) { out += text[i++]; continue; }
        out += mark(best);
        used[best] = 1;
        i += names[best].size();
    }
    return out;
}
inline size_t marks(const json &value) {
    const auto text = value.is_string() ? value.get<std::string>() : value.dump();
    size_t n = 0;
    for (size_t at = 0; (at = text.find(kMark, at)) != std::string::npos; at += kMark.size()) ++n;
    return n / 2;
}

inline Request parse(const json &request, size_t labels) {
    constexpr size_t MiB = 1 << 20;
    if (!request.is_object()) bad("La petición debe ser un objeto JSON");
    for (const char *key : {"image", "videos", "audio", "files"})
        if (request.contains(key)) bad(std::string("Solo se admiten texto e imágenes fijas (\"assets\" o \"images\"): sobra \"") + key + "\"");
    if (!request.contains("state") || !textual(request.at("state"))) bad("Falta \"state\" (texto, objeto o lista)");
    if (!request.contains("questions") || !request.at("questions").is_object() || request.at("questions").empty())
        bad("Falta \"questions\" (objeto con al menos una pregunta)");
    Request out;
    out.state = request.at("state");

    // Las imágenes llegan con nombre en "assets", y el texto las cita, o en orden en "images".
    std::vector<std::string> names;
    const bool named = request.contains("assets"), listed = request.contains("images");
    size_t total = 0;
    const auto add = [&](const std::string &base64, const json &path) {
        if (base64.size() > 4 * ((16 * MiB + 2) / 3)) bad("Cada imagen puede ocupar hasta 16 MiB");
        out.images.push_back(path.is_null() ? Image{unbase64(base64), false} : Image{path.get<std::string>(), true});
        if (path.is_null() && (total += out.images.back().data.size()) > 32 * MiB) bad("Las imágenes pueden ocupar hasta 32 MiB en total");
    };
    if (named && listed) bad("Usa \"assets\" o \"images\", no los dos");
    if (named) {
        if (!request.at("assets").is_object() || request.at("assets").empty()) bad("\"assets\" debe ser un objeto con al menos una imagen");
        for (const auto &[name, a] : request.at("assets").items()) {
            const auto fail = [&name = name](const std::string &what) { bad("assets." + name + ": " + what); };
            if (name.find_first_not_of(" \t\r\n") == std::string::npos || name.size() > 1024 || name.find(kMark) != std::string::npos) bad("Nombre de imagen no válido en \"assets\"");
            const auto field = [&a = a](const char *key) { return a.contains(key) && a.at(key).is_string() ? a.at(key).get<std::string>() : std::string(); };
            if (!a.is_object() || (a.contains("type") && field("type") != "image")) fail("solo se admiten imágenes");
            const auto format = field("format");
            if (!field("path").empty() && !a.contains("data_base64")) add("", a.at("path"));
            else if ((format == "png" || format == "jpg" || format == "jpeg") && !field("data_base64").empty()) add(field("data_base64"), nullptr);
            else fail("hacen falta data_base64 y format (png, jpg o jpeg), o path");
            names.push_back(name);
        }
    } else if (listed) {
        if (!request.at("images").is_array()) bad("\"images\" debe ser una lista");
        for (const auto &v : request.at("images")) {
            if (!v.is_string() || v.get<std::string>().empty()) bad("Cada imagen de \"images\" debe ser una URL data: o una ruta");
            const auto s = v.get<std::string>();
            if (s.rfind("data:", 0)) {
                if (s.find("://") != std::string::npos) bad("Las imágenes de Internet no se descargan: usa una URL data: o una ruta");
                add("", v);
                continue;
            }
            const auto at = s.find(";base64,");
            if (s.rfind("data:image/", 0) || at == std::string::npos) bad("URL data: no válida: debe ser data:image/...;base64,...");
            add(s.substr(at + 8), nullptr);
        }
    }
    std::vector<char> used(names.size());
    const bool pictures = !out.images.empty();
    if (pictures) out.state = expand(out.state, names, used);
    if (pictures && listed) {
        // Cada <image> del texto es el sitio de una imagen. Si no hay ninguno, van todas delante.
        std::string text = out.state.is_string() ? out.state.get<std::string>() : out.state.empty() && out.state.is_object() ? "" : out.state.dump(), before;
        size_t n = 0;
        for (size_t at = 0; (at = text.find("<image>", at)) != std::string::npos; ++n) { const auto m = mark(n); text.replace(at, 7, m); at += m.size(); }
        if (!n) for (size_t i = 0; i < out.images.size(); ++i) before += mark(i) + "\n";
        else if (n != out.images.size()) bad("Hay " + std::to_string(n) + " marcas <image> y " + std::to_string(out.images.size()) + " imágenes");
        out.state = before + text;
    }

    for (const auto &[id, q] : request.at("questions").items()) {
        const auto fail = [&id = id](const std::string &what) { bad("questions." + id + ": " + what); };
        const auto known = [&](const json &v) { return pictures ? expand(v, names, used) : v; };
        if (!q.is_object()) fail("debe ser un objeto");
        Question x{id, {}, "", nullptr, {}};
        if (q.contains("type") && q.at("type").is_string()) x.type = q.at("type");
        if (q.contains("instructions") && !q.at("instructions").is_null()) x.instructions = q.at("instructions");
        if (q.contains("criteria")) x.criteria = q.at("criteria");
        if (!textual(x.instructions)) fail("instructions debe ser texto, objeto o lista");
        x.instructions = known(x.instructions);
        const auto &c = x.criteria;
        if (x.type == "choice") {
            if (!c.is_object() || c.empty()) fail("choice necesita un objeto criteria con opciones");
            for (const auto &[key, text] : c.items()) x.options.push_back({key, known(text)});
        } else if (x.type == "score") {
            if (!c.is_array() || c.empty() || c.size() > 10) fail("score necesita una lista criteria de 1 a 10 niveles");
            for (size_t i = 0; i < c.size(); ++i) x.options.push_back({std::to_string(i), known(c.at(i))});
        } else if (x.type == "noul") {
            if (!c.is_null() && !c.is_object()) fail("criteria debe ser un objeto");
            for (const auto &[key, text] : c.items()) if (key != "true" && key != "false") fail("noul solo admite true y false");
            const auto text = [&](const char *key, const char *fallback) { return c.is_object() && c.contains(key) ? known(c.at(key)) : json(fallback); };
            x.options = {{"false", text("false", "No")}, {"true", text("true", "Yes")}};
            if (c.is_null() || c.empty() || c.begin().key() == "true") std::swap(x.options[0], x.options[1]);
        } else if (x.locate()) {
            const bool blank = x.instructions.is_string() && x.instructions.get<std::string>().find_first_not_of(" \t\r\n") == std::string::npos;
            if (x.type == "box" ? listed : named) fail(x.type == "box" ? "con \"images\" se usa bbox" : "con \"assets\" se usa box");
            if (q.contains("criteria")) fail("localizar no lleva criteria");
            if (marks(out.state) + marks(x.instructions) != 1) fail("localizar necesita una sola imagen en state o instructions");
            if (x.type == "bbox" && (blank || !x.instructions.is_string() || (q.contains("image") && q.at("image") != 0))) fail("bbox necesita instructions y la imagen 0");
            if (blank) x.instructions = "Locate the target object.";
        } else if (x.type == "temporal_grounding") {
            fail("localizar en el tiempo necesita vídeo, que este motor aún no admite");
        } else fail("type debe ser choice, score, noul, box o bbox");
        for (const auto &o : x.options)
            if (!textual(o.description) && !(o.description.is_null() && x.type != "score")) fail("descripción no válida");
        if (x.options.size() > labels) fail("el modelo admite hasta " + std::to_string(labels) + " opciones");
        out.questions.push_back(std::move(x));
    }
    for (size_t i = 0; i < used.size(); ++i) if (!used[i]) bad("Ningún texto cita la imagen \"" + names[i] + "\" de \"assets\"");
    return out;
}

// Los marcadores de control escritos por el usuario no pueden llegar como tokens especiales.
inline std::string escape(const json &value, bool key = false) {
    static const std::string open = "\xef\xbc\x9c", close = "\xef\xbc\x9e";     // ＜ y ＞
    const std::string text = value.is_string() ? value.get<std::string>() : value.dump();
    std::string out;
    for (size_t i = 0; i < text.size();) {
        const auto at = [&](const char *s) { return text.compare(i, std::char_traits<char>::length(s), s) == 0; };
        if (text[i] != '<') { out += text[i++]; continue; }
        if (!key) for (const char *s : {"<video>", "<|im_", "<|vision_", "<|image_pad", "<|video_pad"})
            if (at(s)) bad("Marcador de control inesperado en el texto");
        size_t end = i;
        if (at("<|")) {
            const auto stop = text.find_first_of("<>", i + 2);
            if (stop != std::string::npos && text[stop] == '>' && stop >= i + 3 && text[stop-1] == '|') end = stop;
        } else if (at("<think>") || at("</think>") || (!key && at("<image>"))) end = text.find('>', i);
        if (end == i) out += '<';
        else out += open + text.substr(i + 1, end - i - 1) + close;
        i = end + 1;
    }
    return out;
}

// La plantilla "systemone" del GGUF es fija salvo estos huecos. Se comprueba y se rellena
// sin intérprete de Jinja.
struct Template {
    std::string head;
    explicit Template(const std::string &source) {
        static const std::string tail =
            "{{ state }}\n\nQuestion 0:\nTask type: {{ type }}\n{{ instructions or 'Choose the best matching option.' }}\n"
            "Options:{% for o in options %}{{ '\\n' }}{{ o.label }}: {{ o.key }}: {{ o.description }}{% endfor %}"
            "{{ '\\n<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n<|fim_suffix|>' }}";
        const auto at = source.find("{{ state }}");
        if (at == std::string::npos || source.compare(at, std::string::npos, tail)) throw std::runtime_error("Plantilla systemone desconocida");
        head = source.substr(0, at);
    }
    Prompt render(const Request &r, const Question &q, const std::vector<std::string> &labels) const {
        static const std::string tail = "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        const auto ask = escape(q.instructions);
        size_t images = marks(r.state) + marks(q.instructions);
        for (const auto &o : q.options) images += marks(o.description);
        const auto state = images && r.state.is_object() && r.state.empty() ? "" : escape(r.state);
        std::string s;
        if (q.locate()) {
            s = "<|im_start|>system\nLocate the requested object. Read four normalized xyxy coordinates; do not generate explanatory text.<|im_end|>\n"
                "<|im_start|>user\nState:\n" + state + "\n\nObject to locate:\n" + ask + tail + "<|bbox_x1|>\n<|bbox_y1|>\n<|bbox_x2|>\n<|bbox_y2|>";
        } else {
            s = head + state + "\n\nQuestion 0:\nTask type: " + q.type + "\n" + (ask.empty() ? "Choose the best matching option." : ask) + "\nOptions:";
            for (size_t i = 0; i < q.options.size(); ++i) {
                const auto &o = q.options[i];
                s += "\n" + labels[i] + ": " + escape(o.key, true) + ": " + escape(o.description.is_null() ? json(o.key) : o.description);
            }
            s += tail + "<|fim_suffix|>";
        }
        Prompt p;
        if (r.images.empty()) { p.text = std::move(s); return p; }
        for (size_t from = 0;;) {
            const auto at = s.find(kMark, from);
            if (at == std::string::npos) { p.text += s.substr(from); return p; }
            const auto end = s.find(kMark, at + kMark.size());
            p.images.push_back(std::stoi(s.substr(at + kMark.size(), end - at - kMark.size())));
            p.text += s.substr(from, at - from) + "<|vision_start|><|image_pad|><|vision_end|>";
            from = end + kMark.size();
        }
    }
};

// logits: una puntuación por opción o, para localizar, x1, y1, x2, y2 y la confianza.
inline json answer(const Question &q, const float *logits) {
    if (q.locate()) {
        for (int i = 0; i < 5; ++i) if (!(logits[i] >= 0 && logits[i] <= 1)) throw std::runtime_error("El modelo no pudo localizar el objeto");
        const auto x = std::minmax(logits[0], logits[2]), y = std::minmax(logits[1], logits[3]);
        if (q.type == "box") return {{"type", "box"}, {"confidence", logits[4]}, {"box", {{"left", x.first}, {"top", y.first}, {"right", x.second}, {"bottom", y.second}}}};
        return {{"type", "bbox"}, {"image", 0}, {"coordinate_format", "normalized_xyxy"},
                {"bbox", {{"x1", x.first}, {"y1", y.first}, {"x2", x.second}, {"y2", y.second}}}, {"confidence", logits[4]}, {"confidence_type", "predicted_iou"}};
    }
    const size_t n = q.options.size();
    std::vector<double> p(n);
    double sum = 0;
    const double top = *std::max_element(logits, logits + n);
    if (!std::isfinite(top)) throw std::runtime_error("El modelo no pudo evaluar la pregunta");
    for (size_t i = 0; i < n; ++i) sum += p[i] = std::exp(logits[i] - top);
    for (auto &x : p) x /= sum;
    json out{{"type", q.type}}, all = json::object();
    for (size_t i = 0; i < n; ++i) all[q.options[i].key] = p[i];
    if (q.type == "noul") { out["noul"] = all["true"]; return out; }
    const size_t best = std::max_element(p.begin(), p.end()) - p.begin();
    if (q.type == "choice") {
        out["choice"] = q.options[best].key;
        out["probabilities"] = all;
        out["confidence"] = n < 2 ? 1. : std::max(0., (p[best] - 1. / n) / (1 - 1. / n));
        return out;
    }
    double mean = 0, far = 0, flat = 0;
    json legend = json::object();
    for (size_t i = 0; i < n; ++i) {
        mean += i * p[i];
        far += p[i] * std::fabs(double(i) - double(best));
        flat += std::fabs(double(i) - (n - 1) / 2.) / n;
        legend[q.options[i].key] = q.criteria.at(i);
    }
    out["score"] = mean;
    out["legend"] = legend;
    out["probabilities"] = all;
    out["confidence"] = n < 2 ? 1. : std::max(0., 1 - far / flat);
    return out;
}
} // namespace edge::decision
