// Tokenizador BPE de SenseNova-Decision (qwen35), sin llama.cpp. Lee el vocabulario, los tipos
// y las fusiones del GGUF con src/gguf/gguf.hpp y reproduce el camino de llama.cpp para
// `tokenizer.ggml.model = gpt2` y `tokenizer.ggml.pre = qwen35`:
//   1. los tokens especiales (control y definidos por el usuario) se separan primero;
//   2. el resto se trocea con la expresión regular de qwen35 (unicode_split_qwen35 de llama.cpp);
//   3. cada trozo pasa a bytes codificados como GPT-2 y se fusiona con el ranking de fusiones.
// La comparación con llama.cpp está en tools/qwen35/tokenizer_parity.cpp.
#pragma once

#include "../gguf/gguf.hpp"
#include "unicode_flags.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <iterator>
#include <queue>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace edge::qwen35 {

// Tipos de token del GGUF (igual que llama.cpp).
enum : int32_t { kTokenUnknown = 2, kTokenControl = 3, kTokenUserDefined = 4 };

namespace tok {

// Categorías como las usa llama.cpp: bits del código de categoría y blancos aparte.
constexpr uint32_t kNumber = 0x0002, kLetter = 0x0004, kAccent = 0x0010, kWhite = 0x0100;

inline uint16_t flags_of(uint32_t cpt) {
    if (cpt >= unicode::kMaxCodepoint) return 0x0001;  // UNDEFINED
    // Último inicio menor o igual que cpt.
    const auto it = std::upper_bound(std::begin(unicode::kStarts), std::end(unicode::kStarts), cpt);
    uint16_t f = unicode::kFlags[(it - std::begin(unicode::kStarts)) - 1];
    if (std::binary_search(std::begin(unicode::kWhitespace), std::end(unicode::kWhitespace), cpt)) f |= kWhite;
    return f;
}

// UTF-8 a puntos de código. Una secuencia no válida cuenta como U+FFFD y avanza un byte.
inline std::vector<uint32_t> cpts_from_utf8(const std::string &s) {
    std::vector<uint32_t> out;
    out.reserve(s.size());
    const auto byte = [&](size_t i) { return static_cast<uint8_t>(s[i]); };
    for (size_t i = 0; i < s.size();) {
        const uint8_t b = byte(i);
        size_t n = 0;
        uint32_t cpt = 0, min = 0;
        if (b < 0x80) { out.push_back(b); ++i; continue; }
        if ((b & 0xE0) == 0xC0) { n = 1; cpt = b & 0x1F; min = 0x80; }
        else if ((b & 0xF0) == 0xE0) { n = 2; cpt = b & 0x0F; min = 0x800; }
        else if ((b & 0xF8) == 0xF0) { n = 3; cpt = b & 0x07; min = 0x10000; }
        bool ok = n > 0;
        for (size_t k = 1; ok && k <= n; ++k) {
            if (i + k >= s.size() || (byte(i + k) & 0xC0) != 0x80) ok = false;
            else cpt = (cpt << 6) | (byte(i + k) & 0x3F);
        }
        if (!ok || cpt < min || cpt > 0x10FFFF || (cpt >= 0xD800 && cpt <= 0xDFFF)) {
            out.push_back(0xFFFD);
            ++i;
            continue;
        }
        out.push_back(cpt);
        i += n + 1;
    }
    return out;
}

inline void append_utf8(uint32_t cpt, std::string &out) {
    if (cpt < 0x80) out += static_cast<char>(cpt);
    else if (cpt < 0x800) { out += static_cast<char>(0xC0 | (cpt >> 6)); out += static_cast<char>(0x80 | (cpt & 0x3F)); }
    else if (cpt < 0x10000) {
        out += static_cast<char>(0xE0 | (cpt >> 12));
        out += static_cast<char>(0x80 | ((cpt >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cpt & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (cpt >> 18));
        out += static_cast<char>(0x80 | ((cpt >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((cpt >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cpt & 0x3F));
    }
}

// Mapa de bytes de GPT-2: cada byte pasa a un carácter imprimible (igual que llama.cpp).
inline const std::vector<std::string> &byte_map() {
    static const std::vector<std::string> map = [] {
        std::vector<std::string> m(256);
        std::vector<bool> direct(256, false);
        const auto keep = [&](int lo, int hi) { for (int c = lo; c <= hi; ++c) direct[c] = true; };
        keep(0x21, 0x7E); keep(0xA1, 0xAC); keep(0xAE, 0xFF);
        int n = 0;
        for (int c = 0; c < 256; ++c) {
            std::string s;
            append_utf8(direct[c] ? uint32_t(c) : uint32_t(256 + n++), s);
            m[c] = s;
        }
        return m;
    }();
    return map;
}

// Pretokenizador qwen35 (llama.cpp: unicode_split_qwen35). Devuelve la longitud de cada palabra.
// Regex: (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
inline std::vector<size_t> split_qwen35(const std::vector<uint32_t> &cpts) {
    std::vector<size_t> out;
    const size_t end = cpts.size();
    constexpr uint32_t kNone = 0xFFFFFFFF;
    const auto cpt_at = [&](size_t p) { return p < end ? cpts[p] : kNone; };
    const auto flags_at = [&](size_t p) -> uint16_t { return p < end ? flags_of(cpts[p]) : 0; };
    const auto is_letter = [](uint16_t f) { return (f & kLetter) != 0; };
    const auto is_accent = [](uint16_t f) { return (f & kAccent) != 0; };
    const auto is_number = [](uint16_t f) { return (f & kNumber) != 0; };
    const auto is_white = [](uint16_t f) { return (f & kWhite) != 0; };
    const auto fold = [](uint32_t c) -> uint32_t {
        if (c == 0x17F) return 's';
        if (c >= 'A' && c <= 'Z') return c + 32;
        return c;
    };

    size_t prev = 0;
    const auto add = [&](size_t stop) {
        if (stop > prev) out.push_back(stop - prev);
        prev = stop;
    };

    size_t pos = 0;
    while (pos < end) {
        const uint32_t cpt = cpt_at(pos);
        const uint16_t f = flags_at(pos);

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (cpt == '\'' && pos + 1 < end) {
            const uint32_t n1 = fold(cpt_at(pos + 1));
            if (n1 == 's' || n1 == 't' || n1 == 'm' || n1 == 'd') { pos += 2; add(pos); continue; }
            if (pos + 2 < end) {
                const uint32_t n2 = fold(cpt_at(pos + 2));
                if ((n1 == 'r' && n2 == 'e') || (n1 == 'v' && n2 == 'e') || (n1 == 'l' && n2 == 'l')) {
                    pos += 3; add(pos); continue;
                }
            }
        }

        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (!(cpt == '\r' || cpt == '\n' || is_number(f))) {
            if (is_letter(f) || is_accent(f) || is_accent(flags_at(pos + 1)) || is_letter(flags_at(pos + 1))) {
                ++pos;
                while (is_letter(flags_at(pos)) || is_accent(flags_at(pos))) ++pos;
                add(pos);
                continue;
            }
        }

        // \p{N}
        if (is_number(f)) { ++pos; add(pos); continue; }

        // ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        uint16_t f2 = (cpt == ' ' ? flags_at(pos + 1) : f);
        if (!(is_white(f2) || is_letter(f2) || is_accent(f2) || is_number(f2)) && f) {
            if (cpt == ' ') ++pos;
            while (!(is_white(f2) || is_letter(f2) || is_accent(f2) || is_number(f2)) && f2) {
                f2 = flags_at(++pos);
            }
            uint32_t c2 = cpt_at(pos);
            while (c2 == '\r' || c2 == '\n') c2 = cpt_at(++pos);
            add(pos);
            continue;
        }

        size_t spaces = 0, last_nl = 0;
        while (is_white(flags_at(pos + spaces))) {
            const uint32_t c2 = cpt_at(pos + spaces);
            if (c2 == '\r' || c2 == '\n') last_nl = pos + spaces + 1;
            ++spaces;
        }

        // \s*[\r\n]+
        if (last_nl > 0) { pos = last_nl; add(pos); continue; }
        // \s+(?!\S)
        if (spaces > 1 && cpt_at(pos + spaces) != kNone) { pos += spaces - 1; add(pos); continue; }
        // \s+
        if (spaces > 0) { pos += spaces; add(pos); continue; }

        // Ningún patrón: un carácter suelto.
        add(++pos);
    }
    return out;
}

} // namespace tok

class Tokenizer {
public:
    explicit Tokenizer(const gguf::File &f) {
        const auto *model = f.find("tokenizer.ggml.model");
        const auto *pre = f.find("tokenizer.ggml.pre");
        if (!model || model->s != "gpt2" || !pre || pre->s != "qwen35")
            throw std::runtime_error("El GGUF no trae el tokenizador gpt2/qwen35 de SenseNova");
        const auto *tokens = f.find("tokenizer.ggml.tokens");
        const auto *types = f.find("tokenizer.ggml.token_type");
        const auto *merges = f.find("tokenizer.ggml.merges");
        if (!tokens || !types || !merges || types->items.size() != tokens->items.size())
            throw std::runtime_error("Vocabulario incompleto en el GGUF");

        ids_.reserve(tokens->items.size());
        for (size_t i = 0; i < tokens->items.size(); ++i) {
            const auto &text = tokens->items[i].s;
            ids_[text] = static_cast<int32_t>(i);  // como llama.cpp: gana el último
            const auto type = static_cast<int32_t>(types->items[i].i);
            if (type == kTokenControl || type == kTokenUserDefined || type == kTokenUnknown)
                specials_.push_back({text, static_cast<int32_t>(i)});
        }
        // Como llama.cpp: primero los especiales más largos.
        std::stable_sort(specials_.begin(), specials_.end(),
                         [](const Special &a, const Special &b) { return a.text.size() > b.text.size(); });

        ranks_.reserve(merges->items.size());
        for (size_t i = 0; i < merges->items.size(); ++i) ranks_.emplace(merges->items[i].s, static_cast<int32_t>(i));
    }

    // Igual que llama_tokenize con add_special=false y parse_special=true.
    std::vector<int32_t> encode(const std::string &text) const {
        std::vector<int32_t> out;
        if (text.empty()) return out;

        struct Piece { bool special; int32_t id; std::string text; };
        std::vector<Piece> pieces{{false, 0, text}};
        for (const auto &s : specials_) {
            std::vector<Piece> next;
            next.reserve(pieces.size() + 2);
            for (auto &p : pieces) {
                if (p.special) { next.push_back(std::move(p)); continue; }
                size_t from = 0;
                bool found = false;
                for (;;) {
                    const size_t hit = p.text.find(s.text, from);
                    if (hit == std::string::npos) break;
                    found = true;
                    if (hit > from) next.push_back({false, 0, p.text.substr(from, hit - from)});
                    next.push_back({true, s.id, {}});
                    from = hit + s.text.size();
                }
                if (!found) { next.push_back(std::move(p)); continue; }
                if (from < p.text.size()) next.push_back({false, 0, p.text.substr(from)});
            }
            pieces = std::move(next);
        }

        for (const auto &p : pieces) {
            if (p.special) { out.push_back(p.id); continue; }
            const auto cpts = tok::cpts_from_utf8(p.text);
            std::vector<size_t> words = tok::split_qwen35(cpts);
            size_t at = 0;
            for (const size_t n : words) {
                std::vector<std::string> symbols;
                symbols.reserve(n * 2);
                for (size_t i = at; i < at + n; ++i) {
                    std::string utf8;
                    tok::append_utf8(cpts[i], utf8);
                    for (const char c : utf8) symbols.push_back(tok::byte_map()[static_cast<uint8_t>(c)]);
                }
                at += n;
                bpe(symbols, out);
            }
        }
        return out;
    }

    // Id de un token exacto, o -1.
    int32_t id(const std::string &text) const {
        const auto it = ids_.find(text);
        return it == ids_.end() ? -1 : it->second;
    }

private:
    struct Special { std::string text; int32_t id; };

    // Fusiones por ranking, como llama.cpp: siempre la de menor rango y, a igualdad, la de más a la izquierda.
    void bpe(const std::vector<std::string> &pieces, std::vector<int32_t> &out) const {
        struct Sym { std::string text; int prev, next; };
        std::vector<Sym> sym(pieces.size());
        for (size_t i = 0; i < pieces.size(); ++i) {
            sym[i] = {pieces[i], static_cast<int>(i) - 1, i + 1 < pieces.size() ? static_cast<int>(i) + 1 : -1};
        }
        using Job = std::tuple<int32_t, int, int, size_t>;  // rango, izquierda, derecha, tamaño
        std::priority_queue<Job, std::vector<Job>, std::greater<Job>> queue;
        const auto add = [&](int l, int r) {
            if (l < 0 || r < 0) return;
            const auto it = ranks_.find(sym[l].text + " " + sym[r].text);
            if (it != ranks_.end()) queue.emplace(it->second, l, r, sym[l].text.size() + sym[r].text.size());
        };
        for (size_t i = 1; i < sym.size(); ++i) add(static_cast<int>(i) - 1, static_cast<int>(i));

        while (!queue.empty()) {
            const Job job = queue.top();
            queue.pop();
            const int l = std::get<1>(job), r = std::get<2>(job);
            if (sym[l].text.empty() || sym[r].text.empty() || sym[l].next != r ||
                sym[l].text.size() + sym[r].text.size() != std::get<3>(job)) continue;
            sym[l].text += sym[r].text;
            sym[r].text.clear();
            sym[l].next = sym[r].next;
            if (sym[r].next >= 0) sym[sym[r].next].prev = l;
            add(sym[l].prev, l);
            add(l, sym[l].next);
        }

        for (int i = 0; i != -1; i = sym[i].next) {
            const std::string &s = sym[i].text;
            if (s.empty()) continue;
            const auto it = ids_.find(s);
            if (it != ids_.end()) { out.push_back(it->second); continue; }
            // Sin token para el trozo: cada byte como token propio, si existe.
            for (const char c : s) {
                const auto b = ids_.find(std::string(1, c));
                if (b != ids_.end()) out.push_back(b->second);
            }
        }
    }

    std::unordered_map<std::string, int32_t> ids_;
    std::unordered_map<std::string, int32_t> ranks_;  // "izquierda derecha" -> rango
    std::vector<Special> specials_;
};

} // namespace edge::qwen35
