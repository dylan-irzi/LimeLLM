#!/usr/bin/env bash
# Construye en PC x86-64 los ejecutables con RKNN simulado (tests/npu/fake_rknn.cpp).
# Valida precisión e integración. Sus tiempos no dicen nada del RK3588.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
llama=${LLAMA_DIR:?ruta a las fuentes de llama.cpp de la revisión fijada}
sdk=${RKNN_INCLUDE:?cabeceras RKNN 2.3.2}
out=${OUT:-$HOME/limellm-npu-sim}
mkdir -p "$out"
gen=(); command -v ninja >/dev/null && gen=(-G Ninja)
cmake "${gen[@]}" -S "$llama" -B "$out/llama" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=ON \
  -DGGML_OPENMP=OFF -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF > "$out/cmake.log"
cmake --build "$out/llama" --target llama -j"${JOBS:-8}" > "$out/build.log" 2>&1
flags=(-std=c++17 -O3 -march=native -Wall -Wextra -DEDGE_RKNN -DEDGE_NPU2 -DLLAMA_REV='"a1798caa4710c4e0a59bdad63f2e8aae69e1b65f"'
  -I"$root/src" -I"$root/backends/rknn" -isystem "$llama/include" -isystem "$llama/src" -isystem "$llama/vendor" -isystem "$llama/ggml/include" -isystem "$llama/ggml/src"
  -isystem "$llama/ggml/src/ggml-cpu" -isystem "$sdk")
for f in wuffs-image wuffs-v0.4-impl; do gcc -O2 -w -c "$llama/vendor/wuffs/$f.c" -o "$out/$f.o"; done     # PNG y JPEG
libs=("$out/rust/release/liblimellm_npu.a" "$out/"wuffs-{image,v0.4-impl}.o "$out/llama/src/libllama.a" "$out/llama/ggml/src/"libggml{,-cpu,-base}.a -pthread -ldl -lm)
test -r "${libs[0]}" || { echo "Falta ${libs[0]} (cargo build --release --target x86_64-unknown-linux-gnu)" >&2; exit 1; }
wrap=-Wl,--wrap=ggml_cpu_extra_compute_forward
g++ "${flags[@]}" "$root"/benchmarks/npu/quality.cpp "$root"/backends/rknn/backend.cpp "$root"/tests/npu/fake_rknn.cpp $wrap "${libs[@]}" -o "$out/quality" & a=$!
g++ "${flags[@]}" "$root"/src/{main,engine,decision,picture,platform,gemma4/own}.cpp "$root"/backends/rknn/backend.cpp "$root"/tests/npu/fake_rknn.cpp $wrap "${libs[@]}" -o "$out/limellm-sim" & b=$!
g++ "${flags[@]}" "$root"/tests/qwen35/kernels.cpp -o "$out/qwen35-kernels" & c=$!
g++ "${flags[@]}" "$root"/tests/qwen35/decision.cpp -o "$out/decision" & d=$!
fake=("$root"/tests/npu/fake_rknn.cpp "$out/llama/ggml/src/"libggml{,-cpu,-base}.a -pthread -ldl -lm)
g++ "${flags[@]}" "$root"/tests/qwen35/model.cpp "${fake[@]}" -o "$out/qwen35-model" & e=$!
g++ "${flags[@]}" "$root"/tests/qwen35/vision.cpp "${fake[@]}" -o "$out/qwen35-vision" & f=$!
g++ "${flags[@]}" "$root"/tests/gemma4/vision.cpp "${fake[@]}" -o "$out/gemma4-vision" & i=$!
g++ "${flags[@]}" "$root"/tests/qwen35/image.cpp "$out/"wuffs-{image,v0.4-impl}.o -o "$out/image" & h=$!
g++ "${flags[@]}" "$root"/tests/gemma4/speculative.cpp -pthread -o "$out/gemma4-speculative" & j=$!
g++ "${flags[@]}" "$root"/tests/gemma4/reader.cpp "${fake[@]}" -o "$out/gemma4-reader" & k=$!      # con el modelo real
g++ "${flags[@]}" "$root"/tests/gemma4/npu_attention.cpp "${fake[@]}" -o "$out/gemma4-npu-attention" & l=$!
wait $a
wait $b
wait $c
wait $d
wait $e
wait $f
wait $h
wait $i
wait $j
wait $k
wait $l
"$out/qwen35-kernels"
"$out/decision"
"$out/image"
"$out/gemma4-speculative" - - . 4 kernels
"$out/qwen35-model" "$out/qwen35-model.gguf" & a=$!
"$out/qwen35-vision" "$out/qwen35-vision.gguf"
"$out/gemma4-vision" "$out/gemma4-vision.gguf"
"$out/gemma4-npu-attention" & b=$!
FAKE_RKNN_FAIL=7 "$out/gemma4-npu-attention" & c=$!
FAKE_RKNN_CORRUPT=9 "$out/gemma4-npu-attention" & d=$!
wait $b
wait $c
wait $d
wait $a
echo "$out"
