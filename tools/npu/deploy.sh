#!/usr/bin/env bash
# Copia las fuentes experimentales a la placa y las compila allí contra su glibc.
# Solo escribe en /documents/edgecore/experimental/npu. Reutiliza sin modificarlas
# las bibliotecas de llama.cpp ya compiladas (npu-build) y las cabeceras (rk232).
#   BOARD=root@192.168.4.38 KEY=~/.ssh/edgecore_npu bash tools/npu/deploy.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
board=${BOARD:-root@192.168.4.38}
key=${KEY:-$HOME/.ssh/edgecore_npu}
dest=/documents/edgecore/experimental/npu
(cd rust/rknn && cargo test --offline -q && cargo build --release --offline --target aarch64-unknown-linux-gnu)
tar czf - src backends tests/npu tests/qwen35 tests/gemma4 benchmarks/npu tools/npu tools/bench.py \
  -C rust/rknn/target/aarch64-unknown-linux-gnu/release liblimellm_npu.a |
  ssh -i "$key" -o BatchMode=yes "$board" "mkdir -p $dest && tar xzf - -C $dest && bash $dest/tools/npu/board-build.sh"
