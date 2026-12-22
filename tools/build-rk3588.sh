#!/usr/bin/env bash
# Native Debian Bullseye build. Keep the static CPU executable available.
set -euo pipefail
cd "$(dirname "$0")/.."
rev=a1798caa4710c4e0a59bdad63f2e8aae69e1b65f
hash=115c1a130949f2ae13708453adeedeb2337007d0ba31a22be2be629cb97ea8ca
export RKNN_INCLUDE=${RKNN_INCLUDE:-rk232}
export LLAMA_DIR=${LLAMA_DIR:-npu}
export LLAMA_BUILD=${LLAMA_BUILD:-npu-build}
[[ $(uname -m) == aarch64 ]] || { echo "Requires aarch64 on RK3588(S)" >&2; exit 1; }
for header in rknn_api.h rknn_matmul_api.h; do
  test -r "$RKNN_INCLUDE/$header" || { echo "Missing RKNN 2.3.2 header $header" >&2; exit 1; }
done
if [[ -z ${EDGE_RUST:-} ]]; then
  cargo build --release --locked --offline --manifest-path rust/Cargo.toml
  export EDGE_RUST=rust/target/release/libedgecore_runtime.a
fi
test -r "$EDGE_RUST"
if [[ ! -f "$LLAMA_DIR/CMakeLists.txt" ]]; then
  if [[ ! -f llama-source.tar.gz ]]; then
    curl -fLsS "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$rev" -o llama-source.tar.gz
  fi
  printf '%s  llama-source.tar.gz\n' "$hash" | sha256sum --check -
  mkdir -p "$LLAMA_DIR"
  tar xzf llama-source.tar.gz -C "$LLAMA_DIR" --strip-components=1
fi
cmake -S "$LLAMA_DIR" -B "$LLAMA_BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16 \
  -DGGML_OPENMP=OFF -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build "$LLAMA_BUILD" --target llama -j"${JOBS:-2}"
bash tools/link-rk3588.sh
