"""Construye la cabeza rápida (backends/rknn/fast_head.hpp).

python -I make_head.py MODELO.gguf SALIDA.bin --states A.f32 B.f32 [--bits 128 640 768]

Los estados salen de benchmarks/npu/head_states.cpp. La base ordena las dimensiones por
su peso en los logits para esos estados: con Cx = L L', son los autovectores de L' W'W L.
--bits: cuántas dimensiones llevan 4, 2 y 1 bits. El acierto se mide con
benchmarks/npu/head_check.cpp y estados de peticiones distintas.
"""
import argparse
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "memory"))


def fnv(rows):
    h = 1469598103934665603
    for b in rows:
        h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def main():
    a = argparse.ArgumentParser()
    a.add_argument("model")
    a.add_argument("out")
    a.add_argument("--bits", type=int, nargs=3, default=[128, 640, 768])
    a.add_argument("--ridge", type=float, default=0.1)
    a.add_argument("--states", nargs="+", required=True)
    a = a.parse_args()
    # Import diferido: gguf_resident usa os.sysconf y solo existe en Linux.
    from gguf_resident import read_gguf
    start, *_, infos = read_gguf(a.model)
    offset, size, kind = next((o, b, t) for n, o, b, t in infos if n == "token_embd.weight")
    width = 1536
    assert kind == "Q8_0"
    raw = np.memmap(a.model, np.uint8, "r", start + offset, size).reshape(-1, width // 32, 34)
    tokens = len(raw)
    check = fnv(raw[:: tokens // 16].tobytes())
    w = np.empty((tokens, width), np.float32)
    for i in range(0, tokens, 16384):
        part = np.array(raw[i:i + 16384])
        d = part[:, :, :2].copy().view(np.float16).astype(np.float32)
        w[i:i + 16384] = (part[:, :, 2:].view(np.int8) * d).reshape(-1, width)
    mean = w.mean(0)
    w -= mean           # parte común a todos los tokens: se suma aparte
    x = np.concatenate([np.fromfile(f, np.float32).reshape(-1, width) for f in a.states])
    cx = (x.T @ x).astype(np.float64) / len(x)
    cx += a.ridge * np.trace(cx) / width * np.eye(width)
    left = np.linalg.cholesky(cx)
    lam, v = np.linalg.eigh(left.T @ (w.T @ w).astype(np.float64) @ left)
    lam, v = np.maximum(lam[::-1] / tokens, 1e-12), v[:, ::-1]
    spread = np.sqrt(lam)
    turn = (left @ v / spread).astype(np.float32)               # filas con varianza 1
    project = (np.linalg.solve(left.T, v) * spread).T.astype(np.float32)
    power = lam.astype(np.float32)
    assert sum(a.bits) == width
    step = {4: .3352, 2: .9957, 1: 1.596}                       # igual que fast_head.hpp
    scale = np.empty(tokens, np.float32)
    codes = []
    for i in range(0, tokens, 16384):
        u = w[i:i + 16384] @ turn
        r = np.sqrt((u ** 2).mean(1, keepdims=True))
        r[r == 0] = 1
        u /= r
        num, den, at, parts = (u ** 2 @ power), np.zeros(len(u), np.float32), 0, []
        for n, bits in zip(a.bits, (4, 2, 1)):
            half, part = 2 ** (bits - 1), u[:, at:at + n]
            c = np.clip(np.floor(part / step[bits]), -half, half - 1)
            den += (part * (c + .5) * step[bits]) @ power[at:at + n]
            c = (c + half).astype(np.uint8).reshape(len(u), n // (4 // bits), 4 // bits)
            parts.append(sum(c[:, :, e] << (e * bits) for e in range(4 // bits)).astype(np.uint8))
            at += n
        scale[i:i + 16384] = r[:, 0] * np.where(den > 0, num / np.maximum(den, 1e-20), 1)
        c = np.concatenate(parts, 1).reshape(-1, 32, sum(p.shape[1] for p in parts))
        codes.append((c[:, :16] | c[:, 16:] << 4).transpose(0, 2, 1).tobytes())
    head = struct.pack("<8sIIIIIIQQ16x", b"EDGEHEAD", 2, tokens, width, *a.bits, Path(a.model).stat().st_size, check)
    body = head + mean.astype(np.float32).tobytes() + project.tobytes() + scale.tobytes()
    body += bytes(-len(body) % 64)
    with open(a.out, "wb") as f:
        f.write(body)
        for part in codes:
            f.write(part)
    print(f"{len(x)} estados, {Path(a.out).stat().st_size / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
