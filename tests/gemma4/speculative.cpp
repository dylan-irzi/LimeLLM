// Borrador y caché KV del texto propio de Gemma 4, sin referencia externa: el motor contra sí mismo.
//   speculative_test MODELO.gguf BORRADOR.gguf CARPETA_TEMPORAL [HILOS] [kernels|draft|cache]
#include "../../src/gemma4/draft.hpp"
#include <cstdio>
#include <iterator>
#include <random>
using namespace edge::gemma4;

static int failures = 0;
static void check(bool ok, const std::string &what) {
    std::printf("%-72s %s\n", what.c_str(), ok ? "bien" : "FALLA");
    std::fflush(stdout);
    failures += !ok;
}

// Todos los tamaños de lote dan, bit a bit, lo mismo que las filas de una en una.
static void kernels(int threads) {
    Pool pool(threads);
    std::mt19937 rng(7);
    const int K = 1536, N = 64, M = 9;
    std::vector<uint8_t> raw(size_t(K) / 32 * 18 * N);
    for (auto &b : raw) b = uint8_t(rng());
    for (size_t i = 0; i < raw.size(); i += 18) { const uint16_t h = float_to_half((int(rng() % 2001) - 1000) * 1.7e-5f); std::memcpy(&raw[i], &h, 2); }
    Mat w = make_mat(raw.data(), 2, K, N);
    pack(w, pool);
    std::vector<float> x(size_t(K) * M), all(size_t(N) * M), one(size_t(N) * M);
    std::normal_distribution<float> normal(0, 2);
    for (auto &v : x) v = normal(rng);
    Q8Rows q;
    for (int t = 0; t < M; ++t) { q.resize(1, K); q.set(0, &x[size_t(t) * K]); matmul({{&w, &one[size_t(t) * N]}}, q, 1, pool); }
    for (int m = 1; m <= M; ++m) {
        q.resize(m, K);
        for (int t = 0; t < m; ++t) q.set(t, &x[size_t(t) * K]);
        matmul({{&w, all.data()}}, q, m, pool);
        check(!std::memcmp(all.data(), one.data(), size_t(m) * N * 4), "producto con lote de " + std::to_string(m) + ": idéntico bit a bit a filas sueltas");
    }
}

// La atención de un token no depende del lote, de los hilos ni del reparto, y coincide con la fórmula.
static void attention(int threads) {
    std::mt19937 rng(11);
    std::normal_distribution<float> normal(0, 1);
    for (const bool ring : {true, false}) for (const int64_t p0 : {int64_t(5), int64_t(300), int64_t(700), int64_t(1211), int64_t(4090), int64_t(5631)}) {
        const int dim = ring ? 256 : 512, heads = 8, M = 8;
        Kv kv;
        kv.create(dim, ring ? kRing : 6000, ring);
        std::vector<float> keys(size_t(p0 + M) * dim), values(keys.size()), q(size_t(M) * heads * dim);
        for (auto &x : keys) x = normal(rng) * .15f;
        for (auto &x : values) x = normal(rng);
        for (auto &x : q) x = normal(rng);
        for (int64_t p = 0; p < p0 + M; ++p) kv.set(p, &keys[size_t(p) * dim], &values[size_t(p) * dim]);
        std::vector<float> one(q.size()), some(q.size());
        Pool pool(threads), single(1);
        Attention many(pool), alone(single);
        for (int t = 0; t < M; ++t) alone.run(kv, &q[size_t(t) * heads * dim], 1, heads, p0 + t, 1, &one[size_t(t) * heads * dim]);
        bool same = true;
        for (int round = 0; round < 5; ++round) for (int m : {1, 2, 3, 4, 8}) {
            for (int t = 0; t < M; t += m) { const int n = std::min(m, M - t); many.run(kv, &q[size_t(t) * heads * dim], n, heads, p0 + t, 1, &some[size_t(t) * heads * dim]); }
            same = same && !std::memcmp(one.data(), some.data(), one.size() * 4);
        }
        double worst = 0;
        for (int r = 0; r < M * heads; r += 5) {
            const int64_t p = p0 + r / heads;
            std::vector<double> s, y(dim);
            double top = -1e30, sum = 0;
            for (int64_t k = kv.first(p); k <= p; ++k) { double d = 0; for (int c = 0; c < dim; ++c) d += double(q[size_t(r) * dim + c]) * keys[size_t(k) * dim + c]; s.push_back(d); top = std::max(top, d); }
            for (size_t i = 0; i < s.size(); ++i) { const double e = std::exp(s[i] - top); sum += e; for (int c = 0; c < dim; ++c) y[c] += e * values[(size_t(kv.first(p)) + i) * dim + c]; }
            for (int c = 0; c < dim; ++c) worst = std::max(worst, std::fabs(y[c] / sum - one[size_t(r) * dim + c]));
        }
        // El margen cubre la KV y la consulta en 8 bits; leer una clave equivocada da errores cercanos a 1.
        check(same && worst < .1, std::string(ring ? "atención local" : "atención global") + " en " + std::to_string(p0) + ": igual con cualquier lote; error " + std::to_string(worst));
    }
}

static std::vector<Input> inputs(const std::vector<int32_t> &ids, size_t from = 0) {
    std::vector<Input> in;
    for (size_t i = from; i < ids.size(); ++i) in.push_back({ids[i], nullptr});
    return in;
}
static std::vector<int32_t> plain(Text &lm, int n) {        // desde el estado que acaba de dejar eval
    std::vector<int32_t> out(1);
    lm.choose(1, nullptr, &out[0]);
    while (int(out.size()) < n) {
        const Input in{out.back(), nullptr};
        lm.eval(&in, 1, 1);
        int32_t id;
        lm.choose(1, nullptr, &id);
        out.push_back(id);
    }
    return out;
}

int main(int argc, char **argv) {
    if (argc < 4) { std::fprintf(stderr, "uso: speculative_test MODELO BORRADOR CARPETA [HILOS] [kernels|draft|cache]\n"); return 2; }
    const int threads = argc > 4 ? std::atoi(argv[4]) : 4;
    const std::string only = argc > 5 ? argv[5] : "";
    if (only.empty() || only == "kernels") { kernels(threads); attention(threads); }
    if (only == "kernels") { std::printf(failures ? "FALLA\n" : "todo bien\n"); return failures != 0; }

    Text lm(argv[1], threads, 3072);
    const auto &tk = lm.tokenizer();
    std::string doc;
    for (int i = 0; i < 45; ++i) doc += "Registro " + std::to_string(i) + ": el faro " + std::to_string(i * 7) + " se encendió a las " + std::to_string(i % 24) + " horas.\n";
    const auto chat = [&](const std::string &text) {
        std::vector<int32_t> ids{tk.bos()};
        for (const auto &part : {tk.encode("<|turn>user\n", true), tk.encode(text, false), tk.encode("<turn|>\n<|turn>model\n", true)}) ids.insert(ids.end(), part.begin(), part.end());
        return ids;
    };

    if (only.empty() || only == "draft") {
        Draft draft(argv[2], lm);
        // Un texto corto y otro que da la vuelta al anillo de las capas locales.
        std::string all = doc;
        while (tk.encode(all, false).size() < size_t(kRing)) all += doc.substr(0, 400);
        for (const auto &ids : {chat("Escribe una función en Python que sume una lista."), chat(all + "\nResume los registros.")}) {
            const int n = 40;
            const auto in = inputs(ids);
            lm.reset();
            lm.eval(in.data(), int(in.size()), 1);
            const auto want = plain(lm, n);

            // Lote de cuatro frente a cuatro pasos: mismos estados.
            const auto again = [&] { const bool ok = lm.rewind(int64_t(ids.size()) - 1); lm.eval(&in.back(), 1, 1); return ok; };
            bool back = again();
            std::vector<float> step, batch;
            for (int i = 0; i < 4; ++i) { const Input one{want[i], nullptr}; lm.eval(&one, 1, 1); step.insert(step.end(), lm.hidden(0), lm.hidden(0) + lm.n_embd()); }
            back = back && lm.rewind(int64_t(ids.size()));
            const auto four = inputs({want.begin(), want.begin() + 4});
            lm.eval(four.data(), 4, 4);
            batch.assign(lm.hidden(0), lm.hidden(0) + 4 * lm.n_embd());
            float worst = 0;
            for (size_t i = 0; i < step.size(); ++i) worst = std::max(worst, std::fabs(step[i] - batch[i]));
            std::printf("%zu tokens de entrada: diferencia máxima entre lote y pasos %g\n", ids.size(), worst);
            check(back && worst == 0, "lote de cuatro idéntico bit a bit a cuatro pasos");

            // Siempre tres propuestas, por malas que sean: obliga a rechazar y a retroceder.
            back = again() && back;
            std::vector<int32_t> got(1), out(4);
            lm.choose(1, nullptr, &got[0]);
            draft.observe(lm.hidden(0));
            int offered = 0, taken = 0;
            while (int(got.size()) < n) {
                const int64_t pos = lm.pos();
                std::vector<int32_t> ask{got.back()};
                for (int i = 0; i < 3; ++i) ask.push_back(draft.next(ask.back(), pos).id);
                const auto rows = inputs(ask);
                lm.eval(rows.data(), 4, 4);
                const int done = lm.choose(4, ask.data() + 1, out.data());
                got.insert(got.end(), out.begin(), out.begin() + done);
                back = back && lm.rewind(pos + done);
                draft.observe(lm.hidden(done - 1));
                offered += 3, taken += done - 1;
            }
            got.resize(n);
            std::printf("aceptados %d de %d\n", taken, offered);
            check(back && got == want, "con borrador, los mismos " + std::to_string(n) + " tokens");
            check(taken > 0 && taken < offered, "la prueba acepta y rechaza propuestas");
        }
        const auto ids = chat(all + "\nResume los registros.");
        const std::string file = std::string(argv[3]) + "/speculative-ring.kv";
        lm.rewind(int64_t(ids.size()));
        lm.save(file, ids);
        check(!lm.rewind(100), "no se retrocede a posiciones que el anillo ya no guarda");
        check(lm.restore(file, chat("Hola")) == 0 && lm.pos() == 0, "un principio fuera del anillo no se reutiliza");
        std::remove(file.c_str());
    }

    if (only.empty() || only == "cache") {
        const std::string file = std::string(argv[3]) + "/speculative-test.kv", other = std::string(argv[3]) + "/speculative-test.txt";
        const auto a = chat(doc + "¿A qué hora se encendió el faro 70?"), b = chat(doc + "¿Cuántos registros hay?");
        const auto fresh = [&](const std::vector<int32_t> &ids) { const auto in = inputs(ids); lm.reset(); lm.eval(in.data(), int(in.size()), 1); return plain(lm, 8); };
        const auto rest = [&](const std::vector<int32_t> &ids) { const auto in = inputs(ids, size_t(lm.pos())); lm.eval(in.data(), int(in.size()), 1); return plain(lm, 8); };
        const auto want_a = fresh(a), want_b = fresh(b);
        std::remove(file.c_str());
        check(lm.restore(file, a) == 0, "sin archivo no se reutiliza nada");
        const auto in = inputs(a);
        lm.reset();
        lm.eval(in.data(), int(in.size()), 1);
        lm.save(file, a);
        check(lm.restore(file, a) == int64_t(a.size()) - 1 && rest(a) == want_a, "misma petición: falta un token y el texto es el mismo");
        const int64_t same = lm.restore(file, b);
        check(same > 700 && same < int64_t(b.size()) && std::equal(a.begin(), a.begin() + same, b.begin()) && rest(b) == want_b, "otra pregunta: reutiliza el documento y el texto es el mismo");

        std::fstream f(file, std::ios::in | std::ios::out | std::ios::binary);
        f.seekg(0, std::ios::end);
        const auto size = int64_t(f.tellg());
        f.seekg(size / 2);
        const char was = char(f.get());
        f.seekp(size / 2);
        f.put(char(was ^ 4));
        f.close();
        check(lm.restore(file, a) == 0 && fresh(a) == want_a, "archivo con un bit cambiado: se descarta y se recalcula");
        std::ifstream all(file, std::ios::binary);
        std::string bytes((std::istreambuf_iterator<char>(all)), std::istreambuf_iterator<char>());
        all.close();
        std::ofstream(file, std::ios::binary | std::ios::trunc).write(bytes.data(), size / 3);
        check(lm.restore(file, a) == 0, "archivo cortado: se descarta");
        std::remove(file.c_str());

        std::ofstream(other) << "notas del usuario que no hay que pisar";
        bool refused = false;
        try { lm.restore(other, a); } catch (const std::exception &) { refused = true; }
        std::string kept;
        std::getline(std::ifstream(other), kept);
        check(refused && kept == "notas del usuario que no hay que pisar", "un archivo ajeno da error y queda intacto");
        std::remove(other.c_str());
    }
    std::printf(failures ? "RESULTADO: FALLAN %d comprobaciones\n" : "RESULTADO: todo bien\n", failures);
    return failures != 0;
}
