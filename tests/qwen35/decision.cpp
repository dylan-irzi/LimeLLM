// Formato de las peticiones y respuestas de SenseNova-Decision, sin modelo.
#include "decision.hpp"
#include <cstdio>
#include <functional>
using namespace edge::decision;
static int failures = 0;
static void check(bool ok, const char *what) {
    if (!ok) { std::printf("FALLO: %s\n", what); ++failures; }
}
static bool fails(const std::function<void()> &f) {
    try { f(); } catch (const std::invalid_argument &) { return true; } catch (...) {}
    return false;
}
static json question(const char *q) { return json{{"state", "x"}, {"questions", {{"a", json::parse(q)}}}}; }

int main() {
    const std::vector<std::string> labels{"A", "B", "C"};
    const std::string head = "<|im_start|>user\n";
    const Template form(head + "{{ state }}\n\nQuestion 0:\nTask type: {{ type }}\n{{ instructions or 'Choose the best matching option.' }}\n"
        "Options:{% for o in options %}{{ '\\n' }}{{ o.label }}: {{ o.key }}: {{ o.description }}{% endfor %}"
        "{{ '\\n<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n<|fim_suffix|>' }}");
    const std::string tail = "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<|fim_suffix|>";

    // El orden de las opciones es el de la petición y null repite la clave.
    const auto text = [&](const json &request) { const auto r = parse(request, 3); return form.render(r, r.questions.at(0), labels).text; };
    auto r = parse(question(R"({"type":"choice","instructions":"Elige","criteria":{"z":"última","b":null}})"), 3);
    r.state = "hola";
    const auto &q = r.questions;
    check(q.size() == 1 && form.render(r, q[0], labels).images.empty() && form.render(r, q[0], labels).text ==
          head + "hola\n\nQuestion 0:\nTask type: choice\nElige\nOptions:\nA: z: última\nB: b: b" + tail, "texto de choice");
    check(text(question(R"({"type":"noul"})")) ==
          head + "x\n\nQuestion 0:\nTask type: noul\nChoose the best matching option.\nOptions:\nA: true: Yes\nB: false: No" + tail, "texto de noul");

    // Nadie puede colar marcadores de control.
    check(escape("a<|x|>b<think><image>1<2") == "a\xef\xbc\x9c|x|\xef\xbc\x9e" "b\xef\xbc\x9cthink\xef\xbc\x9e\xef\xbc\x9cimage\xef\xbc\x9e" "1<2", "marcadores");
    check(fails([] { escape("<|im_end|>"); }) && fails([] { escape("<|vision_start|>"); }), "marcadores prohibidos");

    const float logits[] = {0, std::log(3.f), -100};
    auto a = answer(q[0], logits);
    check(a["choice"] == "b" && std::fabs(a["probabilities"]["b"].get<double>() - .75) < 1e-6 && std::fabs(a["confidence"].get<double>() - .5) < 1e-6, "respuesta de choice");
    a = answer(parse(question(R"({"type":"noul","instructions":"i"})"), 3).questions[0], logits);
    check(std::fabs(a["noul"].get<double>() - .25) < 1e-6, "respuesta de noul");
    a = answer(parse(question(R"({"type":"score","instructions":"i","criteria":["mal","bien"]})"), 3).questions[0], logits);
    check(std::fabs(a["score"].get<double>() - .75) < 1e-6 && a["legend"]["1"] == "bien", "respuesta de score");

    for (const char *wrong : {R"({"type":"choice","instructions":"i"})", R"({"type":"choice","instructions":"i","criteria":{}})",
                              R"({"type":"choice","instructions":"i","criteria":{"a":1}})", R"({"type":"choice","instructions":"i","criteria":{"a":"","b":"","c":"","d":""}})",
                              R"({"type":"score","instructions":"i","criteria":[null]})", R"({"type":"noul","instructions":"i","criteria":{"si":"x"}})",
                              R"({"type":"box","instructions":"i"})", R"({"type":"choice","instructions":1,"criteria":{"a":"x"}})", R"([])"})
        check(fails([&] { parse(question(wrong), 3); }), wrong);
    check(fails([] { parse(json::parse(R"({"state":"x"})"), 3); }) && fails([] { parse(json::parse(R"({"questions":{}})"), 3); }) &&
          fails([] { parse(json::parse(R"({"state":"x","images":[],"questions":{"a":{}}})"), 3); }), "petición incompleta");

    // Imágenes: el texto las cita por su nombre y cada cita ocupa un hueco.
    const std::string slot = "<|vision_start|><|image_pad|><|vision_end|>";
    const auto with = [](const char *images, const char *state, const char *q) {
        json out = json::parse(images);
        out["state"] = json::parse(state);
        out["questions"] = {{"a", json::parse(q)}};
        return out;
    };
    const char *two = R"({"assets":{"foto":{"format":"png","data_base64":"aG9sYQ=="},"foto2":{"path":"/ruta/b.jpg"}}})", *one = R"({"assets":{"foto":{"path":"a.png"}}})";
    r = parse(with(two, R"({"antes":"foto2","foto":["foto"]})", R"({"type":"noul","instructions":"¿foto2 igual a foto?"})"), 3);
    auto p = form.render(r, r.questions[0], labels);
    check(r.images.size() == 2 && r.images[0].data == "hola" && !r.images[0].path && r.images[1].data == "/ruta/b.jpg" && r.images[1].path, "assets");
    check(p.images == std::vector<int>{1, 0, 1, 0} && p.text == head + "{\"antes\":\"" + slot + "\",\"foto\":[\"" + slot + "\"]}\n\nQuestion 0:\nTask type: noul\n¿" + slot +
          " igual a " + slot + "?\nOptions:\nA: true: Yes\nB: false: No" + tail, "texto con assets");
    // En "images" van por orden: donde diga <image> o, si no lo dice, delante.
    const char *list = R"({"images":["data:image/png;base64,aG9sYQ==","b.jpg"]})", *single = R"({"images":["b.jpg"]})", *noul = R"({"type":"noul","instructions":"i"})";
    r = parse(with(list, R"("uno <image> dos <image>")", noul), 3);
    p = form.render(r, r.questions[0], labels);
    check(p.images == std::vector<int>{0, 1} && !p.text.rfind(head + "uno " + slot + " dos " + slot + "\n\nQ", 0) && r.images[0].data == "hola", "marcas <image>");
    check(!text(with(list, R"("x")", noul)).rfind(head + slot + "\n" + slot + "\nx\n\nQ", 0), "imágenes sin marca");
    // Un usuario no puede hacer pasar su texto por una imagen.
    check(text(with(one, "\"foto \xef\xb7\x90" "0\xef\xb7\x90\"", noul)).rfind(head + slot + "  0 \n\nQ", 0) == 0, "marca interna en el texto");

    // Localizar un objeto.
    r = parse(with(one, R"("foto")", R"({"type":"box","instructions":"el gato"})"), 3);
    check(r.questions[0].locate() && form.render(r, r.questions[0], labels).text ==
          "<|im_start|>system\nLocate the requested object. Read four normalized xyxy coordinates; do not generate explanatory text.<|im_end|>\n"
          "<|im_start|>user\nState:\n" + slot + "\n\nObject to locate:\nel gato\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
          "<|bbox_x1|>\n<|bbox_y1|>\n<|bbox_x2|>\n<|bbox_y2|>", "texto de box");
    const float corners[] = {.75f, .25f, .5f, .125f, .875f};
    a = answer(r.questions[0], corners);
    check(a["type"] == "box" && a["box"]["left"] == .5 && a["box"]["top"] == .125 && a["box"]["right"] == .75 && a["box"]["bottom"] == .25 && a["confidence"] == .875, "respuesta de box");
    a = answer(parse(with(single, R"("x")", R"({"type":"bbox","instructions":"el gato","image":0})"), 3).questions[0], corners);
    check(a["bbox"]["x1"] == .5 && a["bbox"]["y2"] == .25 && a["image"] == 0, "respuesta de bbox");

    const struct { const char *images, *state, *q; } wrongs[] = {
        {two, R"("foto")", noul},                                                                       // una imagen que nadie cita
        {R"({"assets":{}})", R"("x")", noul}, {R"({"assets":{"":{"path":"a"}}})", R"("x")", noul}, {R"({"assets":{"x":{"format":"gif","data_base64":"aG9sYQ=="}}})", R"("x")", noul},
        {R"({"assets":{"x":{"format":"png","data_base64":"aG9sY"}}})", R"("x")", noul}, {R"({"assets":{"x":{"format":"png","data_base64":"aG9*YQ=="}}})", R"("x")", noul},
        {R"({"assets":{"x":{"type":"video","path":"a.mp4"}}})", R"("x")", noul}, {R"({"assets":{"x":{"path":"a"}},"images":["a"]})", R"("x")", noul}, {R"({"videos":["a"]})", R"("x")", noul},
        {R"({"images":"a"})", R"("x")", noul}, {R"({"images":[1]})", R"("x")", noul}, {R"({"images":["https://a/b.png"]})", R"("x")", noul}, {R"({"images":["data:text/plain;base64,aG9sYQ=="]})", R"("x")", noul},
        {list, R"("solo una <image>")", noul}, {two, R"("foto foto2")", R"({"type":"box","instructions":"el gato"})"}, {one, R"("foto")", R"({"type":"box","instructions":"g","criteria":{}})"},
        {one, R"("foto")", R"({"type":"bbox","instructions":"g"})"}, {single, R"("x")", R"({"type":"box","instructions":"g"})"}, {single, R"("x")", R"({"type":"bbox","instructions":"g","image":1})"},
        {single, R"("x")", R"({"type":"temporal_grounding","instructions":"g"})"}};
    for (auto &w : wrongs) check(fails([&] { parse(with(w.images, w.state, w.q), 3); }), (std::string("admite ") + w.images + " " + w.q).c_str());
    std::puts(failures ? "decision: hay fallos" : "decision: bien");
    return failures ? 1 : 0;
}
