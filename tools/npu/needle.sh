# uso: needle.sh tokens... ; NPU y luego CPU por tamaño
cd /documents/edgecore/experimental/npu; exec 9>/tmp/edgecore-bench.lock; flock -n 9 || exit 1
pgrep -x edgecore && exit 1
ulimit -n 65536
heat(){ cat /sys/class/thermal/thermal_zone*/temp | sort -n | tail -1; }
npu(){ cat /sys/class/devfreq/fdab0000.npu/cur_freq; }
for n in "$@"; do for v in npu cpu; do
  for _ in $(seq 120); do [ $(heat) -lt 63000 ] && break; sleep 2; done
  b=cpu; [ $v = npu ] && b=hybrid
  h0=$(heat); o=results/needle-$n-$v.txt; t0=$(date +%s.%N)
  bin/edgecore-npu-exp --model /documents/edgecore/models/gemma-4-E2B-it-Q4_0.gguf --needle 870487 --depth 50 \
    --ctx $((n+128)) --max-new 128 --block 128 --threads 4 --big --backend $b --npu-mib 1024 > $o 2>&1 9>&- &
  p=$!; m=0; f=9999999999
  while kill -0 $p 2>/dev/null; do h=$(heat); [ $h -gt $m ] && m=$h; q=$(npu); [ $q -lt $f ] && f=$q; [ $m -ge 95000 ] && { kill $p; echo ABORT_TEMP; }; sleep 1; done
  wait $p; rc=$?; t1=$(date +%s.%N)
  echo "== $n $v rc=$rc wall=$(echo "$t1-$t0"|bc) heat0=$h0 max=$m npu_min=$f npu_now=$(npu)"
  tail -4 $o
done; done
echo FIN
