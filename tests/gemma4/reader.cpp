// Lectura con NPU (src/gemma4/reader.hpp) con el modelo real. Los productos INT8 son exactos, así que la KV
// y los estados deben ser los mismos, bit a bit, con la NPU, sin ella y se corte como se corte el texto.
//   reader_test MODELO.gguf [TOKENS, 300] [MiB de NPU, 1024]
// Con FAKE_RKNN_FAIL=N o FAKE_RKNN_CORRUPT=N (tests/npu/fake_rknn.cpp) también debe pasar: sigue la CPU.
#include "../../src/gemma4/reader.hpp"
#include <cstdio>
using namespace edge::gemma4;

static int failures = 0;
static void check(bool ok, const std::string &what) { std::printf("%-70s %s\n", what.c_str(), ok ? "bien" : "FALLA"); std::fflush(stdout); failures += !ok; }

int main(int argc, char **argv) {
    if (argc < 2) { std::fprintf(stderr, "uso: reader_test MODELO [TOKENS] [MiB]\n"); return 2; }
    const int n = std::max(230, argc > 2 ? std::atoi(argv[2]) : 300);    // tres partes de 64 o más
    const uint64_t budget = uint64_t(argc > 3 ? std::atoi(argv[3]) : 1024) << 20;
    Text lm(argv[1], 4, n + 64);
    std::string text;
    for (int i = 0; int(text.size()) < n * 6; ++i) text += "Registro " + std::to_string(i) + ": el faro " + std::to_string(i * 7) + " se encendió a las " + std::to_string(i % 24) + " horas.\n";
    auto ids = lm.tokenizer().encode(text, false);
    ids.insert(ids.begin(), lm.tokenizer().bos());
    ids.resize(n);
    std::vector<Input> in(n);
    std::vector<float> row(size_t(lm.n_embd()));
    lm.embed(1234, row.data());
    for (int i = 0; i < n; ++i) in[i].id = ids[i];
    in[40] = {0, row.data()};                           // una fila de imagen
    // Estados de los últimos tokens y de uno más, escrito por la CPU sobre la KV que dejó la lectura.
    const auto read = [&](Front *front, std::vector<int> cuts) {
        std::vector<float> h;
        lm.reset();
        lm.use_front(front);
        cuts.push_back(n);
        int at = 0;
        for (int to : cuts) { lm.eval(&in[at], to - at, to == n ? 8 : 0); at = to; }
        h.insert(h.end(), lm.hidden(0), lm.hidden(0) + 8 * lm.n_embd());
        lm.eval(&in[1], 1, 1);
        h.insert(h.end(), lm.hidden(0), lm.hidden(0) + lm.n_embd());
        return h;
    };
    const auto want = read(nullptr, {});
    std::vector<float> npu, cpu;
    {
        Reader reader(argv[1], lm, 4, budget);
        npu = read(&reader, {});
        const auto s = reader.stats();
        std::printf("NPU %llu productos, CPU %llu, comprobados %llu, fallos %llu\n", (unsigned long long)s.npu_jobs, (unsigned long long)s.cpu_jobs, (unsigned long long)s.checked, (unsigned long long)s.failed);
        const bool broken = std::getenv("FAKE_RKNN_FAIL") || std::getenv("FAKE_RKNN_CORRUPT");
        check(broken ? s.failed && s.cpu_jobs : budget ? s.npu_jobs && !s.failed : !s.npu_jobs, broken ? "un fallo de la NPU pasa el trabajo a la CPU" : "la NPU hace los productos");
        check(read(&reader, {n / 3, n / 3 + 70}) == npu, "leer en tres partes da los mismos bits");
        lm.use_front(nullptr);
    }
    {
        Reader reader(argv[1], lm, 4, 0);
        check(read(&reader, {}) == npu && !reader.stats().npu_jobs, "sin NPU salen los mismos bits");
        lm.use_front(nullptr);
    }
    const auto part = [&](const std::vector<float> &a, size_t from, size_t to) { double e = 0, t = 0; for (size_t i = from; i < to; ++i) { e += (a[i] - want[i]) * (a[i] - want[i]); t += want[i] * want[i]; } return std::sqrt(e / t); };
    const size_t E = size_t(lm.n_embd());
    std::printf("diferencia con la lectura Q4_0 de la CPU: %.4f al leer y %.4f al seguir escribiendo\n", part(npu, 0, 8 * E), part(npu, 8 * E, 9 * E));
    // La lectura de la CPU también redondea. Una capa o una posición mal puestas dan errores cercanos a 1.
    check(part(npu, 0, 9 * E) < .2, "se parece a la lectura de la CPU");
    std::printf(failures ? "FALLA\n" : "todo bien\n");
    return failures != 0;
}
