#!/bin/bash
# muse-int, COOPERATIVE workload (not Terminal-Bench): HOUSHO_PREFIX_AUTO_FULL (default off): sharing with NO declared boundary; overhead on prompts without a common prefix (PROTOCOL addendum 8)
# benchmarks/coop/PROTOCOL.md addenda 4 / 5. Every run its own process from <= 68 C. Stated: up to 35 minutes.
S=/tmp/claude-1000/s/361883821474/scratchpad; W=/home/shi3z/git/housho-muse-int
BIN=$S/int/bin/hier_bench.v30
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used,power.draw --format=csv,noheader"
OUT=$W/results/coop/raw/hierscale; mkdir -p $OUT
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_DECODE_BATCH=128 HOUSHO_NATIVE_KV_GIB=48
run() { # tag, timeout, args...
  local tag=$1 to=$2; shift 2
  for i in $(seq 60); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "$tag: cooled: $($Q)"
  ( while true; do nvidia-smi -i 0 --query-gpu=timestamp,temperature.gpu,clocks.sm,power.draw,utilization.gpu,clocks_throttle_reasons.active,memory.used --format=csv,noheader,nounits; sleep 5; done ) > $OUT/$tag.gpu.csv &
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
C="--levels 2048,8192,4096 --branch 1,1,2"
for i in $(seq 60); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done
HOUSHO_NATIVE_KV_GIB=12 HOUSHO_MUSE_KV_CHECK=1 HOUSHO_KV_POISON=1 timeout 400 $S/int/bin/prefix_wait_test.v30 $M --n 16 --prefix 2415 --suffix 64 --gen 16 --chunk 1024 --ctx-per-seq 4096 2>&1 | grep -E "case auto|no sharing|switch o|together|waves|FAIL|PREFIX_WAIT_TEST|rror|what\(\)" | cut -c1-300
echo "case list exit ${PIPESTATUS[0]} gpu $($Q)"
HOUSHO_PREFIX_AUTO_FULL=1 run f_w32_full1 700 --mode tree --arm uncached $C --workers 32
run f_w32_hier 700 --mode tree --arm hier $C --workers 32
HOUSHO_PREFIX_AUTO_FULL=1 run f_w32_full2 700 --mode tree --arm uncached $C --workers 32
HOUSHO_PREFIX_AUTO_FULL=1 run f_w128_full 700 --mode tree --arm uncached $C --workers 128
# independent prompts (no common beginning above the minimum): the cost of looking, switch on / off / off / on
HOUSHO_PREFIX_AUTO_FULL=1 run f_mixed_on1 500 --mode mixed --workers 32 --long-every 4 --long 16384 --short 512 --max-tokens 128
run f_mixed_off1 500 --mode mixed --workers 32 --long-every 4 --long 16384 --short 512 --max-tokens 128
run f_mixed_off2 500 --mode mixed --workers 32 --long-every 4 --long 16384 --short 512 --max-tokens 128
HOUSHO_PREFIX_AUTO_FULL=1 run f_mixed_on2 500 --mode mixed --workers 32 --long-every 4 --long 16384 --short 512 --max-tokens 128
echo "end $(date -Is) gpu $($Q)"
