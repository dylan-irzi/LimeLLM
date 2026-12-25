"""Mide qué tensores de un GGUF están residentes en RAM durante una inferencia.

Solo Linux y biblioteca estándar. Lanza el ejecutable, muestrea /proc/<pid>/maps,
smaps_rollup y pagemap cada pocas décimas de segundo, y cruza las páginas presentes
con el rango de cada tensor en el archivo. Así se ve si las tablas grandes
(p. ej. per_layer_token_embd) se leen enteras o solo por filas.

Requiere permisos para leer /proc/<pid>/pagemap (root en la placa).
"""
import argparse
import json
import os
import struct
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path

PAGE = os.sysconf("SC_PAGE_SIZE")
# tipo GGUF -> (nombre, bytes por bloque, elementos por bloque)
TYPES = {
    0: ("F32", 4, 1), 1: ("F16", 2, 1), 2: ("Q4_0", 18, 32), 3: ("Q4_1", 20, 32),
    6: ("Q5_0", 22, 32), 7: ("Q5_1", 24, 32), 8: ("Q8_0", 34, 32), 10: ("Q2_K", 84, 256),
    11: ("Q3_K", 110, 256), 12: ("Q4_K", 144, 256), 13: ("Q5_K", 176, 256),
    14: ("Q6_K", 210, 256), 15: ("Q8_K", 292, 256), 30: ("BF16", 2, 1),
}
SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
          10: "<Q", 11: "<q", 12: "<d"}


def read_gguf(path):
    """Devuelve (inicio de datos, alineación, [(nombre, desplazamiento, bytes, tipo)])."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit("No es un GGUF")
        f.read(4)
        n_tensors, n_kv = struct.unpack("<QQ", f.read(16))

        def rstr():
            n, = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", "replace")

        def rval(t):
            if t == 8:
                return rstr()
            if t == 9:
                et, = struct.unpack("<I", f.read(4))
                count, = struct.unpack("<Q", f.read(8))
                return [rval(et) for _ in range(count)]
            return struct.unpack(SCALAR[t], f.read(struct.calcsize(SCALAR[t])))[0]

        alignment = 32
        for _ in range(n_kv):
            key = rstr()
            t, = struct.unpack("<I", f.read(4))
            value = rval(t)
            if key == "general.alignment":
                alignment = value
        infos = []
        for _ in range(n_tensors):
            name = rstr()
            ndims, = struct.unpack("<I", f.read(4))
            dims = struct.unpack("<%dQ" % ndims, f.read(8 * ndims))
            typ, = struct.unpack("<I", f.read(4))
            offset, = struct.unpack("<Q", f.read(8))
            elements = 1
            for d in dims:
                elements *= d
            if typ not in TYPES:
                raise SystemExit(f"Tipo {typ} sin tabla en {name}")
            _, size, block = TYPES[typ]
            infos.append((name, offset, elements // block * size, TYPES[typ][0]))
        pos = f.tell()
    data_start = (pos + alignment - 1) // alignment * alignment
    return data_start, infos


def category(name):
    if name.startswith("per_layer_token_embd"):
        return "per_layer_token_embd"
    if name.startswith("token_embd"):
        return "token_embd"
    if name.startswith("blk."):
        return "blk (capas)"
    return "otros"


def mappings_for(pid, path):
    result = []
    with open(f"/proc/{pid}/maps") as f:
        for line in f:
            parts = line.split(None, 5)
            if len(parts) == 6 and parts[5].strip() == path:
                start, end = (int(x, 16) for x in parts[0].split("-"))
                result.append((start, end, int(parts[2], 16)))
    return result


def resident_file_pages(pid, mappings):
    """Páginas del archivo (índice de página de archivo) presentes en la tabla del proceso."""
    present = set()
    fd = os.open(f"/proc/{pid}/pagemap", os.O_RDONLY)
    try:
        for start, end, moff in mappings:
            count = (end - start) // PAGE
            buf = os.pread(fd, count * 8, (start // PAGE) * 8)
            for i in range(count):
                entry, = struct.unpack_from("<Q", buf, i * 8)
                if entry >> 63 & 1:
                    present.add(moff // PAGE + i)
    finally:
        os.close(fd)
    return present


def rollup(pid):
    values = {}
    with open(f"/proc/{pid}/smaps_rollup") as f:
        for line in f:
            key, _, rest = line.partition(":")
            if key in ("Rss", "Anonymous", "Pss"):
                values[key] = int(rest.split()[0]) * 1024
    return values


def top_mappings(pid, count=8):
    """Las regiones con más RSS según /proc/<pid>/smaps: ruta o [anon], RSS y tamaño en MiB."""
    rows = []
    current = None
    with open(f"/proc/{pid}/smaps") as f:
        for line in f:
            head = line.split(None, 5)
            if "-" in head[0] and len(head) >= 5 and not line[:1].isspace() and ":" not in head[0]:
                path = head[5].strip() if len(head) == 6 else "[anon]"
                start, end = (int(x, 16) for x in head[0].split("-"))
                current = dict(name=path, size=end - start, rss=0, perms=head[1])
                rows.append(current)
            elif current is not None and line.startswith("Rss:"):
                current["rss"] = int(line.split()[1]) * 1024
    rows = [r for r in rows if r["rss"] > 0]
    rows.sort(key=lambda r: -r["rss"])
    return [dict(name=r["name"], perms=r["perms"], rss_MiB=round(r["rss"] / 2**20, 1),
                 size_MiB=round(r["size"] / 2**20, 1)) for r in rows[:count]]


def resident_by_category(infos, data_start, present):
    totals = defaultdict(int)
    for name, offset, nbytes, _ in infos:
        a = data_start + offset
        b = a + nbytes
        for p in range(a // PAGE, (b - 1) // PAGE + 1):
            if p in present:
                totals[category(name)] += min(b, (p + 1) * PAGE) - max(a, p * PAGE)
    return dict(totals)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exe", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True, help="GGUF usado por EdgeCore")
    p.add_argument("--file", type=Path, required=True, help="Texto de entrada")
    p.add_argument("--ctx", type=int, default=8192)
    p.add_argument("--max-new", type=int, default=64)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--backend", default="cpu")
    p.add_argument("--draft", default="off")
    p.add_argument("--interval", type=float, default=0.25)
    p.add_argument("--output", type=Path, default=Path("results/gguf-resident.json"))
    a = p.parse_args()

    model = str(a.model.resolve())
    data_start, infos = read_gguf(model)
    cmd = [str(a.exe.resolve()), "--model", model, "--file", str(a.file.resolve()),
           "--ctx", str(a.ctx), "--kv", "q8_0", "--block", "128", "--threads", str(a.threads),
           "--max-new", str(a.max_new), "--backend", a.backend, "--draft", a.draft]

    samples = []
    best_rss = 0
    best_smaps = ""
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdout=out, stderr=err)
        t0 = time.monotonic()
        while proc.poll() is None:
            maps = mappings_for(proc.pid, model)
            if maps:
                present = resident_file_pages(proc.pid, maps)
                roll = rollup(proc.pid)
                if (roll.get("Rss") or 0) > best_rss:
                    best_rss = roll.get("Rss") or 0
                    with open(f"/proc/{proc.pid}/smaps") as f:
                        best_smaps = f.read()
                samples.append(dict(t=round(time.monotonic() - t0, 2),
                                    rss=roll.get("Rss"), anon=roll.get("Anonymous"),
                                    resident_file_bytes=len(present) * PAGE,
                                    by_category=resident_by_category(infos, data_start, present),
                                    top=top_mappings(proc.pid)))
            time.sleep(a.interval)
        proc.wait()
        err.seek(0)
        log = err.read().decode(errors="replace")

    if not samples:
        raise SystemExit("No se pudo muestrear: el GGUF no aparece mapeado. Ver stderr:\n" + log[-800:])

    # El pico es la muestra con más RSS. La última suele caer al cerrar el proceso.
    peak = max(samples, key=lambda s: s["rss"] or 0)
    tensor_bytes = defaultdict(int)
    for name, _, nbytes, _ in infos:
        tensor_bytes[category(name)] += nbytes
    summary = {cat: dict(tensor_MiB=round(tensor_bytes[cat] / 2**20, 1),
                         resident_peak_MiB=round(max(s["by_category"].get(cat, 0)
                                                     for s in samples) / 2**20, 1))
               for cat in tensor_bytes}
    result = dict(exit_code=proc.returncode, command=cmd, samples=len(samples),
                  peak_t=peak["t"], peak_rss_MiB=round((peak["rss"] or 0) / 2**20, 1),
                  peak_anon_MiB=round((peak["anon"] or 0) / 2**20, 1),
                  gguf_resident_peak_MiB=round(peak["resident_file_bytes"] / 2**20, 1),
                  by_category=summary, peak_top_mappings=peak["top"], timeline=samples)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    a.output.with_suffix(".smaps.txt").write_text(best_smaps, encoding="utf-8")

    print(f"exit={proc.returncode} muestras={len(samples)} pico_t={peak['t']} s")
    print(f"RSS pico {result['peak_rss_MiB']} MiB | anónima {result['peak_anon_MiB']} MiB | "
          f"páginas del GGUF {result['gguf_resident_peak_MiB']} MiB")
    print(f"{'categoría':22s} {'tamaño MiB':>11s} {'residente pico MiB':>19s}")
    for cat, row in sorted(summary.items(), key=lambda kv: -kv[1]["tensor_MiB"]):
        print(f"{cat:22s} {row['tensor_MiB']:11.1f} {row['resident_peak_MiB']:19.1f}")
    print("Regiones con más RSS en el pico:")
    for row in peak["top"]:
        print(f"  {row['rss_MiB']:8.1f} MiB RSS / {row['size_MiB']:8.1f} MiB  {row['perms']:5s} {row['name']}")


if __name__ == "__main__":
    main()
