# dk.sh tokens  extra-args...   (ENV por delante)
cd /documents/edgecore/experimental/npu; ulimit -n 65536; exec 9>/tmp/edgecore-bench.lock; flock -n 9 || { echo ocupado; exit 1; }
n=$1; shift
for _ in $(seq 90); do [ $(cat /sys/class/thermal/thermal_zone*/temp | sort -n | tail -1) -lt ${COOL:-63000} ] && break; sleep 1; done
t0=$(date +%s.%N)
bin/edgecore-npu-exp --model /documents/edgecore/models/gemma-4-E2B-it-Q4_0.gguf --needle ${KEY:-870487} --depth ${DEPTH:-50} --ctx $((n+128)) --max-new ${NEW:-128} --threads 4 --big "$@" > /tmp/dk.out 2> /tmp/dk.err 9>&-
echo "[$n $*] rc=$? total=$(echo "$(date +%s.%N)-$t0"|bc) temp=$(cat /sys/class/thermal/thermal_zone*/temp | sort -n | tail -1)"
head -c 600 /tmp/dk.out; echo; grep -iE "^edgecore|fallo" /tmp/dk.err
grep -oE '"(setup_ms|prefill_ms|generated_tokens|generation_tps|ttft_ms|npu_failures|peak_rss_kib|disk_[a-z_]+|cached_tokens|kv_load_ms|kv_save_ms)":[0-9.]+' /tmp/dk.err | tr '\n' ' '; echo
