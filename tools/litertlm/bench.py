"""Compara LiteRT-LM con el backend CPU de EdgeCore usando el mismo texto.

Solo biblioteca estándar de Python. Pensado para Linux ARM64 (Orange Pi 5):
usa os.wait4 para leer el pico de RSS de cada proceso hijo.

LiteRT-LM se mide con `litert-lm benchmark`, que informa prefill, decodificación
y tiempo hasta el primer token. EdgeCore se mide con su propia línea EDGECORE.
En ambos lados se registra también el tiempo total del proceso y el pico de memoria.
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import subprocess
import threading
import time
from pathlib import Path

PARAGRAPH = (
    "La lluvia se forma cuando el vapor de agua de la atmósfera se enfría y se "
    "condensa alrededor de partículas diminutas. Las gotas crecen hasta que el aire "
    "ya no puede sostenerlas y caen. Según su tamaño, llegan al suelo como llovizna "
    "o como chaparrón. "
)
INSTRUCTION = "Resume en cinco frases el siguiente texto.\n\n"


LITERT_FIELDS = {
    "prefill_tps": r"Prefill speed:\s+([\d.]+)",
    "decode_tps": r"Decode speed:\s+([\d.]+)",
    "ttft_s": r"Time to first token:\s+([\d.]+)",
    "init_s": r"Init time:\s+([\d.]+)",
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_text(path):
    try:
        return path.read_text().strip("\x00\n ")
    except (OSError, UnicodeError):
        return None


def build_prompt(chars):
    body = INSTRUCTION
    while len(body) < chars:
        body += PARAGRAPH
    return body


def thermal_peak(stop, peaks):
    while not stop.is_set():
        for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
            try:
                value = int(read_text(zone / "temp")) / 1000
            except (TypeError, ValueError):
                continue
            label = zone.name + "/" + (read_text(zone / "type") or "?")
            peaks[label] = max(value, peaks.get(label, value))
        stop.wait(0.5)


def drain(stream, sink):
    for line in iter(stream.readline, b""):
        sink.append(line)


def run_litert(args, prompt):
    """Ejecuta `litert-lm benchmark`. Su salida trae prefill, decodificación y TTFT."""
    cmd = [args.litert_cmd, "benchmark", str(args.model.resolve()),
           "-p", str(args.prompt_tokens), "-d", str(args.max_new),
           "--backend", args.backend, "--cpu-thread-count", str(args.threads),
           "--runs", "1", "--prompt", prompt] + args.litert_arg
    start = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out_lines = []
    err_lines = []
    reader = threading.Thread(target=drain, args=(proc.stderr, err_lines), daemon=True)
    reader.start()
    out_lines_thread = threading.Thread(target=drain, args=(proc.stdout, out_lines), daemon=True)
    out_lines_thread.start()
    _, status, usage = os.wait4(proc.pid, 0)
    proc.returncode = os.waitstatus_to_exitcode(status)
    reader.join()
    out_lines_thread.join()
    wall = time.monotonic() - start
    text = b"".join(out_lines).decode(errors="replace")
    stats = {}
    for key, pattern in LITERT_FIELDS.items():
        match = re.search(pattern, text)
        if match:
            stats[key] = float(match.group(1))
    return dict(cmd=cmd, exit_code=proc.returncode, wall_s=wall,
                peak_rss_kib=usage.ru_maxrss, litert=stats,
                answer=text.strip(), stderr_tail=b"".join(err_lines)[-1500:].decode(errors="replace"))


def run_ours(args, prompt_path):
    """Ejecuta EdgeCore con backend CPU y sin borrador, y lee su línea EDGECORE."""
    cmd = [str(args.our_exe.resolve()), "--model", str(args.our_model.resolve()),
           "--file", str(prompt_path), "--ctx", str(args.ctx), "--kv", "q8_0",
           "--block", "128", "--threads", str(args.threads),
           "--max-new", str(args.max_new), "--backend", "cpu", "--draft", "off"]
    start = time.monotonic()
    done = subprocess.run(cmd, capture_output=True)
    wall = time.monotonic() - start
    log = done.stderr.decode(errors="replace")
    metrics = [json.loads(line[9:]) for line in log.splitlines() if line.startswith("EDGECORE ")]
    return dict(cmd=cmd, exit_code=done.returncode, wall_s=wall,
                answer=done.stdout.decode(errors="replace").strip(),
                metrics=metrics[0] if len(metrics) == 1 else {},
                stderr_tail=log[-1500:])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True,
                   help="Archivo .litertlm de Gemma 4 E2B")
    p.add_argument("--litert-cmd", default="litert-lm")
    p.add_argument("--litert-arg", action="append", default=[],
                   help="Una opción extra para `litert-lm run`. Repetible. "
                        "Escribir --litert-arg=--opcion=valor")
    p.add_argument("--backend", choices=["cpu", "gpu"], default="cpu")
    p.add_argument("--our-exe", type=Path, help="Ejecutable edgecore para la referencia CPU")
    p.add_argument("--our-model", type=Path, help="GGUF de Gemma 4 E2B para EdgeCore")
    p.add_argument("--ctx", type=int, default=8192)
    p.add_argument("--chars", type=int, default=2300,
                   help="Longitud aproximada del texto (unos 576 tokens en español)")
    p.add_argument("--max-new", type=int, default=64, help="Tokens de salida (decodificación)")
    p.add_argument("--prompt-tokens", type=int, default=576,
                   help="Tokens de entrada que LiteRT-LM ajusta al texto")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--output", type=Path, default=Path("results/litertlm.jsonl"))
    a = p.parse_args()
    if not hasattr(os, "wait4"):
        p.error("Requiere Linux (os.wait4).")
    if a.our_exe and not a.our_model:
        p.error("--our-exe necesita --our-model")
    if a.repeat < 1:
        p.error("--repeat debe ser al menos 1")

    a.output.parent.mkdir(parents=True, exist_ok=True)
    prompt = build_prompt(a.chars)
    prompt_path = a.output.with_name("prompt-litertlm.txt")
    prompt_path.write_text(prompt, encoding="utf-8")

    env = dict(device=read_text(Path("/proc/device-tree/model")),
               kernel=platform.release(), machine=platform.machine(),
               prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
               prompt_chars=len(prompt), max_new=a.max_new, threads=a.threads,
               litert_model_sha256=sha256(a.model),
               our_model_sha256=sha256(a.our_model) if a.our_model else None,
               our_executable_sha256=sha256(a.our_exe) if a.our_exe else None)

    failed = 0
    with a.output.open("a", encoding="utf-8") as out:
        for rep in range(a.repeat):
            # Orden alternado para que el calor no favorezca siempre a la misma parte.
            order = ["ours", "litert"] if rep % 2 == 0 else ["litert", "ours"]
            for name in order:
                if name == "ours" and not a.our_exe:
                    continue
                temps = {}
                stop = threading.Event()
                sampler = threading.Thread(target=thermal_peak, args=(stop, temps), daemon=True)
                sampler.start()
                stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
                if name == "ours":
                    row = run_ours(a, prompt_path)
                    valid = row["exit_code"] == 0 and bool(row["metrics"]) and bool(row["answer"])
                else:
                    row = run_litert(a, prompt)
                    valid = row["exit_code"] == 0 and {"prefill_tps", "decode_tps"} <= row["litert"].keys()
                stop.set()
                sampler.join()
                row.update(env, engine=name, repetition=rep, utc=stamp,
                           peak_c=temps or None, valid=valid)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                wall = round(row["wall_s"], 2)
                print(f"rep {rep} {name:6s} válido {valid} segundos {wall}", flush=True)
                failed += not valid
    if failed:
        raise SystemExit(f"{failed} ejecuciones no válidas. Ver stderr_tail en {a.output}")


if __name__ == "__main__":
    main()
