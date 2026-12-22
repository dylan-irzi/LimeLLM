"""Pruebas reproducibles sobre el binario real. Solo biblioteca estándar de Python."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import platform
import random
import re
import subprocess
import tempfile
import time


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    try:
        return path.read_text().strip("\x00\n ")
    except (OSError, UnicodeError):
        return None


def sample(temps):
    for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            value = int(read(zone / "temp")) / 1000
        except (ValueError, TypeError):
            continue
        label = zone.name + "/" + (read(zone / "type") or "?")
        temps[label] = max(value, temps.get(label, value))


def run(cmd):
    temps = {}
    npu = {}
    start = time.monotonic()
    # No bloquear el hijo cuando stderr contiene los detalles del cargador.
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        with subprocess.Popen(cmd, stdout=out, stderr=err) as proc:
            try:
                while True:
                    sample(temps)
                    load = read(Path("/sys/kernel/debug/rknpu/load")) or ""
                    for core, percent in re.findall(r"Core(\d+):\s*(\d+)%", load):
                        npu[core] = max(npu.get(core, 0), int(percent))
                    try:
                        proc.wait(timeout=0.2)
                        break
                    except subprocess.TimeoutExpired:
                        pass
            except BaseException:
                proc.kill()
                raise
        out.seek(0)
        err.seek(0)
        answer = out.read().decode(errors="replace").strip()
        log = err.read().decode(errors="replace")
    metrics = [json.loads(line[9:]) for line in log.splitlines() if line.startswith("EDGECORE ")]
    ok = proc.returncode == 0 and len(metrics) == 1
    return dict(exit_code=proc.returncode, elapsed_s=time.monotonic() - start,
                peak_c=temps or None, npu_peak_percent=npu or None,
                answer=answer, error=None if ok else log[-1500:],
                metrics=metrics[0] if ok else {})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exe", type=Path, default=Path("build/edgecore"))
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--contexts", nargs="+", type=int, default=[8192])
    p.add_argument("--kv", choices=["q4_0", "q8_0", "f16"], default="q8_0")
    p.add_argument("--block", type=int, default=128)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--big", action="store_true")
    p.add_argument("--backend", choices=["cpu", "hybrid", "auto"])
    p.add_argument("--npu-mib", type=int, default=128)
    p.add_argument("--depths", nargs="+", type=int, default=[0, 50, 100])
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--recall", action="store_true")
    a = p.parse_args()
    if a.repeat < 1 or any(not 256 <= c <= 131072 for c in a.contexts):
        p.error("Se requiere repeat >= 1 y 256 <= contexto <= 131072")
    rng = random.Random(a.seed)
    env = dict(device=read(Path("/proc/device-tree/model")), kernel=platform.release(),
               machine=platform.machine(), model_sha256=sha256(a.model),
               executable_sha256=sha256(a.exe), seed=a.seed)
    failed = 0
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("a", encoding="utf-8") as f:
        for ctx in a.contexts:
            for rep in range(a.repeat):
                for depth in (a.depths if a.recall else [None]):
                    limit = 24 if a.recall else 64
                    cmd = [str(a.exe.resolve()), "--model", str(a.model.resolve()), "--ctx",
                           str(ctx), "--kv", a.kv, "--block", str(a.block), "--threads",
                           str(a.threads), "--max-new", str(limit)]
                    if a.big:
                        cmd.append("--big")
                    if a.backend:
                        cmd.extend(["--backend", a.backend, "--npu-mib", str(a.npu_mib)])
                    expected = None
                    if a.recall:
                        expected = str(rng.randint(200000, 999999))
                        cmd.extend(["--needle", expected, "--depth", str(depth)])
                    else:
                        cmd.extend(["--prompt", "Explica en cinco frases cómo se forma la lluvia."])
                    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
                    row = run(cmd)
                    m = row["metrics"]
                    valid = bool(m and m["ctx"] == ctx and m["generated_tokens"] > 0
                                 and m["evaluated_tokens"] >= m["prompt_tokens"])
                    if a.recall:
                        valid = valid and m["prompt_tokens"] + limit == ctx
                    if a.backend == "hybrid":
                        valid = valid and m.get("npu_used", 0) > 0 and m["npu_failures"] == 0
                    correct = (valid and row["answer"] == expected) if a.recall else None
                    row.update(env, utc=stamp, command=cmd, repetition=rep, depth=depth,
                               expected=expected, valid=valid, exact_match=correct)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    print(ctx, rep, depth, "válido", valid, "acierto", correct,
                          "segundos", round(row["elapsed_s"], 2), flush=True)
                    failed += not valid or correct is False
                    if not valid:
                        raise SystemExit("Ejecución inválida. Ver el último registro en " + str(a.output))
    if failed:
        raise SystemExit(f"{failed} respuestas sin coincidencia exacta")


if __name__ == "__main__":
    main()
