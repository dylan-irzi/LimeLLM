#!/usr/bin/env bash
# Se ejecuta en la Orange Pi. No instala nada ni toca bin/ del proyecto.
set -euo pipefail
cd "$(dirname "$0")/../.."
base=${EDGE_BASE:-/documents/edgecore}
llama=${LLAMA_DIR:-$base/npu}; build=${LLAMA_BUILD:-$base/npu-build}; sdk=${RKNN_INCLUDE:-$base/rk232}
for f in "$llama/include/llama.h" "$build/src/libllama.a" "$sdk/rknn_matmul_api.h"; do
  test -r "$f" || { echo "Falta $f. Definir LLAMA_DIR, LLAMA_BUILD o RKNN_INCLUDE." >&2; exit 1; }
done
mkdir -p bin
flags=(-std=c++17 -O3 -march=armv8.2-a+fp16+dotprod -Wall -Wextra -Wno-deprecated-declarations -DEDGE_RKNN -DEDGE_NPU2
  -DLLAMA_REV='"a1798caa4710c4e0a59bdad63f2e8aae69e1b65f"' -Isrc -Ibackends/rknn -isystem "$sdk"
  -isystem "$llama/include" -isystem "$llama/src" -isystem "$llama/ggml/include" -isystem "$llama/ggml/src" -isystem "$llama/ggml/src/ggml-cpu")
libs=(-Wl,--wrap=ggml_cpu_extra_compute_forward libedgecore_npu.a "$build/src/libllama.a"
  "$build/ggml/src/"libggml{,-cpu,-base}.a -lrknnrt -pthread -ldl -lm)
g++ "${flags[@]}" tests/npu/kernels.cpp -o bin/kernels-test
g++ "${flags[@]}" benchmarks/npu/npu_bench.cpp -lrknnrt -pthread -o bin/npu-bench
g++ "${flags[@]}" -c backends/rknn/backend.cpp -o bin/backend.o
g++ "${flags[@]}" src/{main,engine,platform}.cpp bin/backend.o "${libs[@]}" -o bin/edgecore-npu-exp
g++ "${flags[@]}" benchmarks/npu/quality.cpp bin/backend.o "${libs[@]}" -o bin/npu-quality
g++ "${flags[@]}" benchmarks/npu/decode_batch.cpp bin/backend.o "${libs[@]}" -o bin/decode-batch
bin/kernels-test
