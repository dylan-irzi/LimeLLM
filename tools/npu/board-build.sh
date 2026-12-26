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
  -isystem "$llama/include" -isystem "$llama/src" -isystem "$llama/vendor" -isystem "$llama/ggml/include" -isystem "$llama/ggml/src" -isystem "$llama/ggml/src/ggml-cpu")
libs=(-Wl,--wrap=ggml_cpu_extra_compute_forward liblimellm_npu.a "$build/src/libllama.a"
  bin/wuffs-image.o bin/wuffs-v0.4-impl.o "$build/ggml/src/"libggml{,-cpu,-base}.a -lrknnrt -pthread -ldl -lm)
for f in wuffs-image wuffs-v0.4-impl; do gcc -O2 -w -c "$llama/vendor/wuffs/$f.c" -o "bin/$f.o"; done     # PNG y JPEG
g++ "${flags[@]}" tests/npu/kernels.cpp -o bin/kernels-test
g++ "${flags[@]}" tests/qwen35/kernels.cpp -o bin/qwen35-kernels-test
g++ "${flags[@]}" tests/qwen35/decision.cpp -o bin/decision-test
g++ "${flags[@]}" tests/qwen35/image.cpp bin/wuffs-*.o -o bin/image-test
for t in model vision; do g++ "${flags[@]}" "tests/qwen35/$t.cpp" "$build/ggml/src/"libggml{,-cpu,-base}.a -lrknnrt -pthread -ldl -lm -o "bin/qwen35-$t-test"; done
g++ "${flags[@]}" tests/gemma4/vision.cpp "$build/ggml/src/"libggml{,-cpu,-base}.a -lrknnrt -pthread -ldl -lm -o bin/gemma4-vision-test
g++ "${flags[@]}" tests/gemma4/speculative.cpp -pthread -o bin/gemma4-speculative-test
g++ "${flags[@]}" tests/gemma4/reader.cpp "$build/ggml/src/"libggml{,-cpu,-base}.a -lrknnrt -pthread -ldl -lm -o bin/gemma4-reader-test   # con el modelo
g++ "${flags[@]}" tests/gemma4/npu_attention.cpp "$build/ggml/src/"libggml{,-cpu,-base}.a -lrknnrt -pthread -ldl -lm -o bin/gemma4-npu-attention-test
g++ "${flags[@]}" benchmarks/gemma4/read_bench.cpp "$build/ggml/src/"libggml{,-cpu,-base}.a -lrknnrt -pthread -ldl -lm -o bin/read-bench
g++ "${flags[@]}" benchmarks/npu/vision_check.cpp bin/wuffs-*.o "$build/ggml/src/"libggml{,-cpu,-base}.a -lrknnrt -pthread -ldl -lm -o bin/vision-check
g++ "${flags[@]}" benchmarks/npu/npu_bench.cpp -lrknnrt -pthread -o bin/npu-bench
g++ "${flags[@]}" -c backends/rknn/backend.cpp -o bin/backend.o
g++ "${flags[@]}" src/{main,engine,decision,picture,platform,gemma4/own}.cpp bin/backend.o "${libs[@]}" -o bin/limellm-npu-exp
g++ "${flags[@]}" benchmarks/npu/quality.cpp bin/backend.o "${libs[@]}" -o bin/npu-quality
g++ "${flags[@]}" benchmarks/npu/decode_batch.cpp bin/backend.o "${libs[@]}" -o bin/decode-batch
g++ "${flags[@]}" benchmarks/npu/head_states.cpp bin/backend.o "${libs[@]}" -o bin/head-states
g++ "${flags[@]}" benchmarks/npu/head_check.cpp "$build/ggml/src/"libggml{,-cpu,-base}.a -pthread -ldl -lm -o bin/head-check
bin/kernels-test
bin/qwen35-kernels-test
bin/decision-test
bin/image-test
bin/qwen35-model-test bin/qwen35-model.gguf
bin/qwen35-vision-test bin/qwen35-vision.gguf
bin/gemma4-vision-test bin/gemma4-vision.gguf
bin/gemma4-speculative-test - - . 4 kernels
bin/gemma4-npu-attention-test
