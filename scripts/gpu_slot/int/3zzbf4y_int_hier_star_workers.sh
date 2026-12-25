#!/bin/bash
# muse-int, COOPERATIVE workload (not Terminal-Bench): hierarchy scaling, star: workers 8-256 (single runs)
# benchmarks/coop/PROTOCOL.md addenda 4 / 5. Every run its own process from <= 68 C. Stated: up to 60 minutes.
S=/tmp/claude-1000/s/361883821474/scratchpad; W=/home/shi3z/git/housho-muse-int
BIN=$S/int/bin/hier_bench.v24
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used,power.draw --format=csv,noheader"
OUT=$W/results/coop/raw/hierscale; mkdir -p $OUT
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_DECODE_BATCH=128 HOUSHO_NATIVE_KV_GIB=48
run() { # tag, timeout, args...
  local tag=$1 to=$2; shift 2
  for i in $(seq 60); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "$tag: cooled: $($Q)"
  ( while true; do nvidia-smi -i 0 --query-gpu=timestamp,temperature.gpu,clocks.sm,power.draw,utilization.gpu,clocks_throttle_reasons.active --format=csv,noheader,nounits; sleep 5; done ) > $OUT/$tag.gpu.csv &
  local tp=$!
  timeout $to $BIN $M --material $W/benchmarks/coop/data/material.txt --out $OUT/$tag.json "$@" 2>&1 | grep -E "HIER|^  |^    |rror|what\(\)" | cut -c1-1200
  echo "$tag: exit ${PIPESTATUS[0]} $(date -Is) gpu $($Q)"
  kill $tp 2>/dev/null
  python3 -I - $OUT/$tag.gpu.csv $tag <<'PY'
import sys
rows = [[x.strip() for x in l.split(",")] for l in open(sys.argv[1]) if l.count(",") >= 5]
load = [r for r in rows if float(r[4]) >= 50] or rows
if load:
    t = [float(r[1]) for r in load]; ck = [float(r[2]) for r in load]; p = [float(r[3]) for r in load]
    print("%s: GPU under load (%d samples of 5 s): temperature %.0f-%.0f C, clock min %.0f mean %.0f MHz, power mean %.0f max %.0f W, throttle reasons %s"
          % (sys.argv[2], len(load), min(t), max(t), min(ck), sum(ck) / len(ck), sum(p) / len(p), max(p), " ".join(sorted(set(r[5] for r in load)))))
PY
}
run w8_hier 900 --mode tree --arm hier --levels 2048,8192,4096 --branch 1,1,2 --workers 8
run w8_auto 900 --mode tree --arm auto --levels 2048,8192,4096 --branch 1,1,2 --workers 8
run w16_hier 900 --mode tree --arm hier --levels 2048,8192,4096 --branch 1,1,2 --workers 16
run w16_auto 900 --mode tree --arm auto --levels 2048,8192,4096 --branch 1,1,2 --workers 16
run w64_hier 900 --mode tree --arm hier --levels 2048,8192,4096 --branch 1,1,2 --workers 64
run w64_auto 900 --mode tree --arm auto --levels 2048,8192,4096 --branch 1,1,2 --workers 64
run w256_hier 900 --mode tree --arm hier --levels 2048,8192,4096 --branch 1,1,2 --workers 256
run w256_auto 900 --mode tree --arm auto --levels 2048,8192,4096 --branch 1,1,2 --workers 256
run w8_flat 900 --mode tree --arm flat --levels 2048,8192,4096 --branch 1,1,2 --workers 8
run w16_flat 900 --mode tree --arm flat --levels 2048,8192,4096 --branch 1,1,2 --workers 16
run w64_flat 900 --mode tree --arm flat --levels 2048,8192,4096 --branch 1,1,2 --workers 64
run w8_uncached 900 --mode tree --arm uncached --levels 2048,8192,4096 --branch 1,1,2 --workers 8
run w16_uncached 900 --mode tree --arm uncached --levels 2048,8192,4096 --branch 1,1,2 --workers 16
echo "end $(date -Is) gpu $($Q)"
