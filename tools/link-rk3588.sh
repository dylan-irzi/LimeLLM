#!/usr/bin/env bash
# Link on the board against its own glibc, libstdc++ and RKNN runtime.
set -euo pipefail
src=${LLAMA_DIR:-npu}
build=${LLAMA_BUILD:-npu-build}
sdk=${RKNN_INCLUDE:-rk232}
rust=${EDGE_RUST:-liblimellm_runtime.a}
mkdir -p bin
for f in wuffs-image wuffs-v0.4-impl; do gcc -O2 -w -c "$src/vendor/wuffs/$f.c" -o "bin/$f.o"; done
g++ -std=c++17 -O3 -march=armv8.2-a+fp16+dotprod -Wall -Wextra \
  -DEDGE_RKNN -DLLAMA_REV='"a1798caa4710c4e0a59bdad63f2e8aae69e1b65f"' \
  -isystem "$src/vendor" -I"$src/include" -I"$src/src" -I"$src/ggml/include" -I"$src/ggml/src" \
  -I"$src/ggml/src/ggml-cpu" -isystem "$sdk" \
  src/{main,engine,decision,picture,platform,rknn}.cpp bin/wuffs-{image,v0.4-impl}.o -Wl,--wrap=ggml_cpu_extra_compute_forward \
  "$rust" "$build/src/libllama.a" "$build/ggml/src/"libggml{,-cpu,-base}.a \
  -lrknnrt -pthread -ldl -lm -o bin/limellm-rk3588
bin/limellm-rk3588 --help
