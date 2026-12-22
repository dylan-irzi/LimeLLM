#!/usr/bin/env bash
# Mediciones en la placa. Uso: board-bench.sh micro|profile|e2e
# El candado evita dos benchmarks simultáneos. Espera a que la placa se enfríe y
# aborta si alguien más está ejecutando inferencia.
set -euo pipefail
cd "$(dirname "$0")/../.."
base=${EDGE_BASE:-/documents/edgecore}
model=${MODEL:-$base/models/gemma-4-E2B-it-Q4_0.gguf}
exec 9> /tmp/edgecore-bench.lock
flock -n 9 || { echo "Otro benchmark en curso" >&2; exit 1; }
pgrep -a edgecore && { echo "Hay un proceso edgecore activo" >&2; exit 1; }
mkdir -p results
heat() { cat /sys/class/thermal/thermal_zone*/temp | sort -n | tail -1; }
cool() { for _ in $(seq 90); do [ "$(heat)" -lt "${COOL:-60000}" ] && return; sleep 2; done; echo "aviso: $(heat) m°C tras 180 s" >&2; }
stamp() { echo "{\"utc\":\"$(date -u +%FT%TZ)\",\"kernel\":\"$(uname -r)\",\"driver\":\"$(cat /sys/kernel/debug/rknpu/version 2>/dev/null)\",\"npu_gov\":\"$(cat /sys/class/devfreq/fdab0000.npu/governor)\",\"dmc\":\"$(cat /sys/class/devfreq/dmc/cur_freq 2>/dev/null)\"}"; }
ulimit -n 65536
B=bin/npu-bench
case ${1:?micro|profile|e2e} in
micro)
  out=results/micro.jsonl; stamp >> $out
  $B caps | tee -a $out
  $B mem | tee -a $out
  $B sweep --types int8,fp16,int4 --m 128 --reps 20 | tee -a $out
  cool
  $B sweep --types int8 --shapes 1536x12288,6144x1536,1536x2560 --m 1,2,4,8,16,32,64,128,256,512 --reps 20 | tee -a $out
  $B sweep --types int8 --shapes 1536x12288,6144x1536 --m 1024 --reps 10 | tee -a $out   # activación dual, bloque 512
  cool
  for v in "--cores 1" "--cores 2" "--layout norm" "--mem nocache" "--sync manual" "--submit little" "--share-a 0" "--split k"; do
    $B sweep --types int8 --shapes 1536x12288,6144x1536 --m 128 --reps 20 $v | tee -a $out
  done ;;
profile)
  for v in "cpu 0" "cpu 1" "hybrid 1"; do
    set -- $v; cool
    EDGE_NPU_PROFILE=1 EDGE_BF16=$2 bin/edgecore-npu-exp --model "$model" --needle 870487 --depth 50 --ctx 640 \
      --max-new 24 --block 128 --threads 4 --big --backend "$1" --npu-mib 1024 2>&1 | grep -E '^(EDGE|[0-9])' | sed "s/^/$1 bf16=$2 /" | tee -a results/profile.txt
  done ;;
e2e)
  # Orden alternado: referencia original, CPU con BF16 y NPU en cada repetición.
  for rep in $(seq "${REPS:-3}"); do for v in "$base/bin/edgecore-rk3588 cpu 0" "bin/edgecore-npu-exp cpu 0" "bin/edgecore-npu-exp cpu 1" "bin/edgecore-npu-exp hybrid 1"; do
    set -- $v; cool
    EDGE_BF16=$3 python3 "${BENCH:-tools/bench.py}" --exe "$1" --model "$model" --big --recall --contexts "${CTX:-640}" \
      --depths 50 --backend "$2" --npu-mib 768 --block "${BLOCK:-128}" --seed "$rep" --output "results/e2e-bf16_$3.jsonl"
  done; done ;;
esac
