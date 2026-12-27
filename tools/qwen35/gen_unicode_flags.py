#!/usr/bin/env python3
"""Genera src/qwen35/unicode_flags.hpp a partir de src/unicode-data.cpp de llama.cpp.

Uso: python3 tools/qwen35/gen_unicode_flags.py <ruta>/llama.cpp/src/unicode-data.cpp

Las tablas de llama salen del script scripts/gen-unicode-data.py de llama.cpp (MIT) y de los
ficheros UCD de Unicode. Este script no inventa nada: solo cambia el formato a arrays constantes.
"""
import pathlib
import re
import sys

SRC = pathlib.Path(sys.argv[1])
OUT = pathlib.Path(__file__).resolve().parents[2] / "src" / "qwen35" / "unicode_flags.hpp"

text = SRC.read_text(encoding="utf-8")


def block(name: str) -> str:
    start = text.index(name)
    end = text.index("};", start)
    return text[start:end]


ranges = re.findall(r"\{\s*(0x[0-9A-Fa-f]+)\s*,\s*(0x[0-9A-Fa-f]+)\s*\}", block("unicode_ranges_flags = {"))
whitespace = re.findall(r"0x[0-9A-Fa-f]+", block("unicode_set_whitespace = {"))
assert ranges and whitespace, "no se encontraron las tablas"
starts = [int(a, 16) for a, _ in ranges]
flags = [int(b, 16) for _, b in ranges]
assert starts == sorted(starts) and starts[0] == 0 and starts[-1] == 0x110000, "rangos inesperados"

lines = []
lines.append("// Tablas de categorías Unicode para el pretokenizador qwen35 (generado; no editar a mano).")
lines.append("// Origen: src/unicode-data.cpp de llama.cpp (MIT), generado con su script de Unicode.")
lines.append("// Regenerar con tools/qwen35/gen_unicode_flags.py.")
lines.append("#pragma once")
lines.append("")
lines.append("#include <cstdint>")
lines.append("")
lines.append("namespace edge::qwen35::unicode {")
lines.append("")
lines.append("// Bits igual que llama.cpp: número 0x2, letra 0x4, marca 0x10, mayúscula/minúscula, etc.")
lines.append("// El último inicio es 0x110000 y marca el final de la tabla.")
lines.append(f"inline constexpr uint32_t kMaxCodepoint = 0x110000;")
lines.append(f"inline constexpr uint32_t kStarts[{len(starts)}] = {{")
for i in range(0, len(starts), 8):
    lines.append("    " + ", ".join(f"0x{s:06X}" for s in starts[i:i + 8]) + ",")
lines.append("};")
lines.append(f"inline constexpr uint16_t kFlags[{len(flags)}] = {{")
for i in range(0, len(flags), 12):
    lines.append("    " + ", ".join(f"0x{f:04X}" for f in flags[i:i + 12]) + ",")
lines.append("};")
lines.append(f"inline constexpr uint32_t kWhitespace[{len(whitespace)}] = {{")
lines.append("    " + ", ".join(w.upper().replace("0X", "0x") for w in whitespace) + ",")
lines.append("};")
lines.append("")
lines.append("}  // namespace edge::qwen35::unicode")
lines.append("")

OUT.write_text("\n".join(lines), encoding="utf-8", newline="\n")
print(f"{OUT}: {len(starts)} rangos, {len(whitespace)} espacios")
