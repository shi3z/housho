#!/bin/bash
# muse-int, COOPERATIVE multi-agent workload (benchmarks/coop/PROTOCOL.md; not a Terminal-Bench measurement):
# automatic prefix sharing (declared prefix + HOUSHO_PREFIX_WAIT=1), all 12 cells. About 15 minutes.
# Official sampling, default reasoning strength, one run per cell, cells back to back on a hot GPU (sustained load).
S=/tmp/claude-1000/s/361883821474/scratchpad; W=/home/shi3z/git/housho-muse-int
BIN=$S/int/bin/coop_bench.v14
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
OUT=$W/results/coop/raw; mkdir -p $OUT
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
for i in $(seq 60); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "cooled: $($Q)"
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_DECODE_BATCH=128 HOUSHO_NATIVE_KV_GIB=48 HOUSHO_DUP_CENSUS=1 HOUSHO_PREFIX_WAIT=1
( while true; do sleep 60; echo "  gpu $($Q)"; done ) &
TP=$!
timeout 1140 $BIN $M --material $W/benchmarks/coop/data/material.txt --assignments $W/benchmarks/coop/data/assignments.json --out-dir $OUT \
  --cells auto:2048:8,auto:2048:32,auto:2048:64,auto:8192:8,auto:8192:32,auto:8192:64,auto:16384:8,auto:16384:32,auto:16384:64,auto:32768:8,auto:32768:32,auto:32768:64 2>&1 | grep -E "COOP|rror|what\(\)|not inside|does not fit" | cut -c1-900
echo "exit ${PIPESTATUS[0]} $(date -Is) gpu $($Q)"
kill $TP 2>/dev/null
echo "end $(date -Is) gpu $($Q)"
