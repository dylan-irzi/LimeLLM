// Tokenizador BPE de Gemma 4 (tokenizer.ggml.model = "gemma4"), sin byte-encoding.
// Reproduce el camino de llama.cpp: partir por tokens especiales, cambiar espacios por U+2581,
// partir por saltos de línea, fusionar con las reglas BPE en orden de rango y caer a <0xHH>.
#pragma once

#include <algorithm>
#include <cstdint>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "../gguf/gguf.hpp"

namespace edge::tok {

enum TokenType : int32_t { kNormal = 1, kUnknown = 2, kControl = 3, kUserDefined = 4, kByte = 6 };

class Gemma4 {
public:
    explicit Gemma4(const gguf::File &f) {
        const auto *model = f.find("tokenizer.ggml.model");
        if (!model || model->s != "gemma4") throw std::runtime_error("el modelo no es gemma4");
        const auto *tokens = f.find("tokenizer.ggml.tokens");
        const auto *types = f.find("tokenizer.ggml.token_type");
        const auto *merges = f.find("tokenizer.ggml.merges");
        if (!tokens || !types || !merges) throw std::runtime_error("faltan tokens, token_type o merges");
        if (types->items.size() != tokens->items.size()) throw std::runtime_error("token_type no coincide con tokens");

        text_.reserve(tokens->items.size());
        type_.reserve(tokens->items.size());
        for (size_t i = 0; i < tokens->items.size(); ++i) {
            const auto &t = tokens->items[i].s;
            text_.push_back(t);
            type_.push_back(static_cast<int32_t>(types->items[i].i));
            ids_.emplace(t, static_cast<int32_t>(i));
        }
        // Igual que llama.cpp: los marcadores de fin de turno son de control aunque el GGUF diga otra cosa,
        // y "</s>" pasa a normal cuando conviven con "<|tool_response>".
        for (const char *eog : {"<eos>", "<turn|>", "<|tool_response>", "</s>"}) {
            const int32_t id = find(eog);
            if (id >= 0 && type_[id] != kControl) type_[id] = kControl;
        }
        if (find("</s>") >= 0 && find("<|tool_response>") >= 0) type_[find("</s>")] = kNormal;
        for (size_t i = 0; i < type_.size(); ++i) {
            if (type_[i] == kControl || type_[i] == kUserDefined || type_[i] == kUnknown)
                specials_.push_back(static_cast<int32_t>(i));
        }
        // Igual que llama.cpp: los especiales más largos primero.
        std::stable_sort(specials_.begin(), specials_.end(), [&](int32_t a, int32_t b) {
            return text_[a].size() > text_[b].size();
        });

        ranks_.reserve(merges->items.size());
        for (size_t r = 0; r < merges->items.size(); ++r) ranks_.emplace(merges->items[r].s, static_cast<int32_t>(r));

        unk_ = find("<unk>");
        bos_ = find("<bos>");
    }

    int32_t bos() const { return bos_; }
    size_t vocab_size() const { return text_.size(); }
    const std::string &text(int32_t id) const { return text_.at(id); }
    int32_t type(int32_t id) const { return type_.at(id); }

    // parse_special: reconoce tokens de control y de usuario en el texto, como llama_tokenize(parse_special=true).
    std::vector<int32_t> encode(const std::string &input, bool parse_special) const {
        std::vector<Frag> frags;
        if (!input.empty()) frags.push_back({false, -1, input});
        partition(frags, parse_special);

        std::vector<int32_t> out;
        for (const auto &f : frags) {
            if (f.is_token) { out.push_back(f.id); continue; }
            std::string text = f.text;
            escape_spaces(text);
            for (const auto &piece : split_newlines(text)) bpe(piece, out);
        }
        return out;
    }

private:
    struct Frag { bool is_token; int32_t id; std::string text; };
    struct Bigram { int32_t rank; int32_t left; int32_t right; std::string merged; };
    struct Cmp {
        bool operator()(const Bigram &a, const Bigram &b) const {
            if (a.rank != b.rank) return a.rank > b.rank;   // menor rango primero
            return a.left > b.left;                           // a igualdad, el de la izquierda
        }
    };
    struct Sym { std::string text; int32_t prev; int32_t next; bool alive; };

    std::vector<std::string> text_;
    std::vector<int32_t> type_;
    std::vector<int32_t> specials_;
    std::unordered_map<std::string, int32_t> ids_;
    std::unordered_map<std::string, int32_t> ranks_;  // clave "izquierda derecha"
    int32_t unk_ = -1;
    int32_t bos_ = -1;

    int32_t find(const std::string &s) const {
        auto it = ids_.find(s);
        return it == ids_.end() ? -1 : it->second;
    }

    void partition(std::vector<Frag> &frags, bool parse_special) const {
        for (int32_t id : specials_) {
            const int32_t ty = type_[id];
            if (!parse_special && (ty == kControl || ty == kUnknown)) continue;
            const std::string &needle = text_[id];
            std::vector<Frag> next;
            for (auto &f : frags) {
                if (f.is_token) { next.push_back(f); continue; }
                size_t start = 0;
                while (true) {
                    const size_t at = f.text.find(needle, start);
                    if (at == std::string::npos) break;
                    if (at > start) next.push_back({false, -1, f.text.substr(start, at - start)});
                    next.push_back({true, id, needle});
                    start = at + needle.size();
                }
                if (start < f.text.size()) next.push_back({false, -1, f.text.substr(start)});
            }
            frags.swap(next);
        }
    }

    // llama_escape_whitespace: cada ' ' pasa a U+2581 (E2 96 81).
    static void escape_spaces(std::string &s) {
        std::string out;
        out.reserve(s.size() + 16);
        for (char c : s) {
            if (c == ' ') out += "\xE2\x96\x81";
            else out += c;
        }
        s.swap(out);
    }

    // Parte en rachas de no-salto y rachas de saltos, como el regex newlines de llama.cpp.
    static std::vector<std::string> split_newlines(const std::string &s) {
        std::vector<std::string> parts;
        size_t i = 0;
        while (i < s.size()) {
            const bool nl = s[i] == '\n';
            size_t j = i;
            while (j < s.size() && (s[j] == '\n') == nl) ++j;
            parts.push_back(s.substr(i, j - i));
            i = j;
        }
        return parts;
    }

    static size_t utf8_len(unsigned char c) {
        if ((c & 0xE0) == 0xC0) return 2;
        if ((c & 0xF0) == 0xE0) return 3;
        if ((c & 0xF8) == 0xF0) return 4;
        return 1;
    }

    void bpe(const std::string &piece, std::vector<int32_t> &out) const {
        // Un fragmento de solo saltos de línea que existe como token se emite tal cual.
        if (piece.find_first_not_of('\n') == std::string::npos) {
            const int32_t id = find(piece);
            if (id >= 0) { out.push_back(id); return; }
        }

        std::vector<Sym> syms;
        for (size_t off = 0; off < piece.size();) {
            const size_t len = std::min(piece.size() - off, utf8_len(static_cast<unsigned char>(piece[off])));
            const int32_t idx = static_cast<int32_t>(syms.size());
            syms.push_back({piece.substr(off, len), idx - 1, -1, true});
            if (idx > 0) syms[idx - 1].next = idx;
            off += len;
        }

        std::priority_queue<Bigram, std::vector<Bigram>, Cmp> queue;
        auto add = [&](int32_t l, int32_t r) {
            if (l < 0 || r < 0) return;
            auto it = ranks_.find(syms[l].text + " " + syms[r].text);
            if (it == ranks_.end()) return;
            queue.push({it->second, l, r, syms[l].text + syms[r].text});
        };
        for (int32_t i = 0; i + 1 < static_cast<int32_t>(syms.size()); ++i) add(i, i + 1);

        while (!queue.empty()) {
            const Bigram b = queue.top();
            queue.pop();
            auto &L = syms[b.left];
            auto &R = syms[b.right];
            if (!L.alive || !R.alive || L.next != b.right || L.text + R.text != b.merged) continue;
            L.text = b.merged;
            R.alive = false;
            L.next = R.next;
            if (R.next >= 0) syms[R.next].prev = b.left;
            add(L.prev, b.left);
            add(b.left, L.next);
        }

        if (syms.empty()) return;
        for (int32_t i = 0; i >= 0; i = syms[i].next) {
            const auto &s = syms[i];
            if (!s.alive) continue;
            const int32_t id = find(s.text);
            if (id >= 0) { out.push_back(id); continue; }
            // Sin token: cada byte pasa a <0xHH>.
            static const char *hex = "0123456789ABCDEF";
            for (unsigned char c : s.text) {
                const std::string byte_text = std::string("<0x") + hex[c >> 4] + hex[c & 15] + ">";
                const int32_t bid = find(byte_text);
                out.push_back(bid >= 0 ? bid : unk_);
            }
        }
    }
};

} // namespace edge::tok
