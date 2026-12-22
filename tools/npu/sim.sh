#!/usr/bin/env bash
# Construye en PC x86-64 los ejecutables con RKNN simulado (tests/npu/fake_rknn.cpp).
# Valida precisión e integración. Sus tiempos no dicen nada del RK3588.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
llama=${LLAMA_DIR:?ruta a las fuentes de llama.cpp de la revisión fijada}
sdk=${RKNN_INCLUDE:?cabeceras RKNN 2.3.2}
out=${OUT:-$HOME/edgecore-npu-sim}
mkdir -p "$out"
gen=(); command -v ninja >/dev/null && gen=(-G Ninja)
cmake "${gen[@]}" -S "$llama" -B "$out/llama" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=ON \
  -DGGML_OPENMP=OFF -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF > "$out/cmake.log"
cmake --build "$out/llama" --target llama -j"${JOBS:-8}" > "$out/build.log" 2>&1
flags=(-std=c++17 -O3 -march=native -Wall -Wextra -DEDGE_RKNN -DEDGE_NPU2 -DLLAMA_REV='"a1798caa4710c4e0a59bdad63f2e8aae69e1b65f"'
  -I"$root/src" -I"$root/backends/rknn" -isystem "$llama/include" -isystem "$llama/src" -isystem "$llama/ggml/include" -isystem "$llama/ggml/src"
  -isystem "$llama/ggml/src/ggml-cpu" -isystem "$sdk")
libs=("$out/rust/release/libedgecore_npu.a" "$out/llama/src/libllama.a" "$out/llama/ggml/src/"libggml{,-cpu,-base}.a -pthread -ldl -lm)
test -r "${libs[0]}" || { echo "Falta ${libs[0]} (cargo build --release --target x86_64-unknown-linux-gnu)" >&2; exit 1; }
wrap=-Wl,--wrap=ggml_cpu_extra_compute_forward
g++ "${flags[@]}" "$root"/benchmarks/npu/quality.cpp "$root"/backends/rknn/backend.cpp "$root"/tests/npu/fake_rknn.cpp $wrap "${libs[@]}" -o "$out/quality" & a=$!
g++ "${flags[@]}" "$root"/src/{main,engine,platform}.cpp "$root"/backends/rknn/backend.cpp "$root"/tests/npu/fake_rknn.cpp $wrap "${libs[@]}" -o "$out/edgecore-sim" & b=$!
wait $a
wait $b
echo "$out"
