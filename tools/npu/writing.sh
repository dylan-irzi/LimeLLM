# Se ejecuta en la placa. Escritura con temperatura y relojes: NAME=x COOL=54000 bash writing.sh ARGUMENTOS
cd /documents/edgecore/experimental/npu; ulimit -n 65536; exec 9>/tmp/edgecore-bench.lock; flock -n 9 || { echo ocupado; exit 1; }
T() { cat /sys/class/thermal/thermal_zone*/temp | sort -n | tail -1; }
for _ in $(seq 150); do [ $(T) -lt ${COOL:-52000} ] && break; sleep 1; done
t=$(T)
( while :; do echo "$(T) $(cat /sys/devices/system/cpu/cpufreq/policy{4,6}/scaling_cur_freq /sys/class/devfreq/dmc/cur_freq | tr '\n' ' ')"; sleep 1; done > /tmp/gen.mon ) 9>&- & m=$!
bin/edgecore-npu-exp --model /documents/edgecore/models/gemma-4-E2B-it-Q4_0.gguf --threads 4 --big "$@" > /tmp/gen.out 2> /tmp/gen.err 9>&-
kill $m
echo "== $NAME temp $t -> $(T)"
grep -oE '"(prompt_tokens|cached_tokens|prefill_ms|generated_tokens|generation_tps|npu_failures|peak_rss_kib|setup_ms|draft_[a-z]+)":[0-9.]+' /tmp/gen.err | tr '\n' ' '; echo; grep -iE "error|fallo " /tmp/gen.err
tail -n 13 /tmp/gen.mon | awk '{a+=$1;b+=$2;c+=$3;d+=$4;n++} END{printf "ultimos 13s: %.0f C, A76 %.0f/%.0f MHz, DDR %.0f MHz\n",a/n/1000,b/n/1000,c/n/1000,d/n/1e6}'
cp /tmp/gen.out /tmp/gen-$NAME.out; head -c ${SHOW:-150} /tmp/gen.out; echo
