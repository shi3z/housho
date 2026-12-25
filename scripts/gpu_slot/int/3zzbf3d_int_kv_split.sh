#!/bin/bash
# muse-int, COOPERATIVE workload (not Terminal-Bench): Global / Local K/V pool split (HOUSHO_MUSE_KV_REF_CTX, existing): is one pool exhausted while the other has room (PROTOCOL addendum 9)
# benchmarks/coop/PROTOCOL.md addenda 4 / 5. Every run its own process from <= 68 C. Stated: up to 40 minutes.
S=/tmp/claude-1000/s/361883821474/scratchpad; W=/home/shi3z/git/housho-muse-int
BIN=$S/int/bin/hier_bench.v31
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
X="--mode mixed --workers 128 --long-every 0 --short 2048 --max-tokens 128"
# 128 independent 2K prompts, 48 GiB. REF 65536 = the split a server with 64K positions per sequence gets.
HOUSHO_MUSE_KV_REF_CTX=65536 run s_ind128_ref64k 700 $X
run s_ind128_refdefault 700 $X
HOUSHO_MUSE_KV_REF_CTX=16384 run s_ind128_ref16k 700 $X
HOUSHO_MUSE_KV_REF_CTX=65536 run s_ind128_ref64k_b 700 $X
# the same question with a shared three-level prefix (pages of both pools shared)
HOUSHO_MUSE_KV_REF_CTX=65536 run s_hier128_ref64k 700 --mode tree --arm hier $C --workers 128
run s_hier128_refdefault 700 --mode tree --arm hier $C --workers 128
# mixed lengths: every 4th prompt 16K
HOUSHO_MUSE_KV_REF_CTX=65536 run s_mix128_ref64k 900 --mode mixed --workers 128 --long-every 4 --long 16384 --short 2048 --max-tokens 128
run s_mix128_refdefault 900 --mode mixed --workers 128 --long-every 4 --long 16384 --short 2048 --max-tokens 128
echo "end $(date -Is) gpu $($Q)"
