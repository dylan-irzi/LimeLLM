// Compara el tokenizador propio (src/qwen35/tokenizer.hpp) con llama_tokenize de llama.cpp
// sobre el GGUF de SenseNova. Solo para desarrollo: necesita llama.cpp compilado, así que no
// forma parte del build normal.
// Uso: tokenizer_parity MODELO.gguf [archivos de texto...]
// Sin archivos usa un corpus fijo y 3000 cadenas aleatorias (semilla fija).
#include "../../src/gguf/gguf.hpp"
#include "../../src/qwen35/tokenizer.hpp"

#include "llama.h"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::vector<llama_token> reference(const llama_vocab *v, const std::string &s) {
    const int n = -llama_tokenize(v, s.data(), int32_t(s.size()), nullptr, 0, false, true);
    std::vector<llama_token> ids(size_t(n > 0 ? n : 0));
    if (n > 0 && llama_tokenize(v, s.data(), int32_t(s.size()), ids.data(), n, false, true) != n) ids.clear();
    return ids;
}

std::string show(const std::string &s) {
    std::string out;
    for (const unsigned char c : s) {
        if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out += char(c);
    }
    return out.size() > 120 ? out.substr(0, 120) + "..." : out;
}

std::string corpus_random(std::mt19937 &rng) {
    // Mezcla de bloques Unicode, espacios, puntuación, contracciones y especiales.
    static const std::vector<std::string> pool = {
        "a", "B", "z", "Ñ", "é", "e\xcc\x81", "ß", "ſ", "İ", "ǅ", "Ω", "ж", "Ж", "中", "文", "あ", "カ", "한",
        "١", "٣", "०", "५", "²", "½", "Ⅻ", "0", "9", " ", " ", " ", "\t", "\n", "\r\n", "\r",
        "\xc2\xa0", "\xe3\x80\x80", "\xe2\x80\x8b", "\xe2\x80\x8c", "\xe2\x80\x8d",
        "'", "'s", "'S", "'re", "'RE", "'ll", "'d", "'m", "'t", "'ve", "'LL", "’s",
        ".", ",", "!", "?", "-", "(", ")", "[", "]", "{", "}", "<", ">", "/", "\\", "\"", "`", "~", "@", "#",
        "$", "%", "^", "&", "*", "_", "+", "=", "|", ";", ":",
        "😀", "👍🏽", "🇨🇴", "∑", "→", "€", "£", "©",
        "<|im_end|>", "<|im_start|>", "<think>", "</think>", "<|image_pad|>", "<|endoftext|>", "<|vision_start|>", "<", "|",
        "\xf0\x9f\x98", "\xe4\xb8",  // cortes de UTF-8 válido solo como prefijo
        "Hola", "mundo", "decision", "Bogotá", "Cali", "naïve", "crème", "ñandú",
    };
    std::uniform_int_distribution<size_t> pick(0, pool.size() - 1), len(1, 40);
    std::string s;
    const size_t n = len(rng);
    for (size_t i = 0; i < n; ++i) s += pool[pick(rng)];
    return s;
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) { std::cerr << "uso: tokenizer_parity MODELO.gguf [archivos...]\n"; return 2; }
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();

    auto mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) { std::cerr << "llama no pudo cargar el GGUF\n"; return 1; }
    const llama_vocab *vocab = llama_model_get_vocab(model);

    const edge::gguf::File file(argv[1]);
    const edge::qwen35::Tokenizer mine(file);

    std::vector<std::string> cases = {
        "", "a", " ", "  ", "\n", "\r\n", "\n\n\n", "Hola, ¿cómo estás?", "I'm sure they're fine; we'll see. It's 'quoted'.",
        "1234567890", "x = 3.14159 + 2e10", "中文测试，标点。", "日本語のテキスト、ひらがな・カタカナ", "한국어 텍스트",
        "emoji 😀👍🏽🇨🇴 ok", "e\xcc\x81t\xcc\x81" "e", "नमस्ते दुनिया", "مرحبا بالعالم", "Привет, мир!",
        "  leading and trailing  ", "tab\there", "nbsp\xc2\xa0here", "ideographic\xe3\x80\x80space",
        "<|im_start|>user\nHola<|im_end|>\n<|im_start|>assistant\n", "<think>\n\n</think>\n\n",
        "text with <|image_pad|><|image_pad|> pads", "partial <|im_e", "<|endoftext|>after", "a<|im_end|>",
        "https://example.com/path?q=1&x=%20", "CamelCaseWords snake_case_words kebab-case-words",
        "    indented code\n        more\n", "number 1000000 and 12,345.67", "ΑΒΓ αβγ ΣΊΣΥΦΟΣ",
        "\u0130stanbul \u017Fchnell", "a\u200bb\u200cc\u200dd",
    };
    std::mt19937 rng(20261226);
    for (int i = 0; i < 3000; ++i) cases.push_back(corpus_random(rng));
    for (int a = 2; a < argc; ++a) {
        std::ifstream f(argv[a], std::ios::binary);
        if (!f) { std::cerr << "no se pudo abrir " << argv[a] << '\n'; return 1; }
        std::stringstream ss;
        ss << f.rdbuf();
        const std::string whole = ss.str();
        // Trozos de 2000 bytes, cortados en fronteras de línea para no partir caracteres.
        size_t from = 0;
        while (from < whole.size()) {
            size_t to = std::min(whole.size(), from + 2000);
            if (to < whole.size()) {
                const size_t nl = whole.rfind('\n', to);
                if (nl != std::string::npos && nl > from) to = nl + 1;
            }
            cases.push_back(whole.substr(from, to - from));
            from = to;
        }
    }

    size_t bad = 0, tokens = 0;
    for (const auto &c : cases) {
        const auto want = reference(vocab, c);
        const auto got = mine.encode(c);
        tokens += want.size();
        if (std::vector<int32_t>(want.begin(), want.end()) == got) continue;
        if (++bad <= 10) {
            size_t at = 0;
            while (at < want.size() && at < got.size() && int32_t(want[at]) == got[at]) ++at;
            std::cout << "DIFF caso \"" << show(c) << "\" posición " << at
                      << " llama=" << (at < want.size() ? want[at] : -1)
                      << " propio=" << (at < got.size() ? got[at] : -1)
                      << " (longitudes " << want.size() << " y " << got.size() << ")\n";
        }
    }
    std::cout << "casos " << cases.size() << ", tokens de referencia " << tokens << ", diferencias " << bad << '\n';

    llama_model_free(model);
    llama_backend_free();
    return bad ? 1 : 0;
}
