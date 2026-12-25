#!/bin/bash
# muse-int, COOPERATIVE multi-agent workload (benchmarks/coop/PROTOCOL.md; not a Terminal-Bench measurement):
# PRELOAD AND FORK, private 128: the 10 cells that 3zzb6 did not reach (it stopped after 2K x 8 and 2K x 32: the driver left the
# sequences of a finished fork cell allocated; build v18 frees them between cells and prints errors).
# Cells arm:common tokens:workers:private tokens. Official sampling, default reasoning strength, one run per cell,
# cells back to back on a hot GPU (sustained load). Stated: up to 28 minutes (longer than 20).
S=/tmp/claude-1000/s/361883821474/scratchpad; W=/home/shi3z/git/housho-muse-int
BIN=$S/int/bin/coop_bench.v18
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
OUT=$W/results/coop/raw; mkdir -p $OUT
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
for i in $(seq 60); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "cooled: $($Q)"
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_DECODE_BATCH=128 HOUSHO_NATIVE_KV_GIB=48 HOUSHO_DUP_CENSUS=1 HOUSHO_PREFIX_WAIT=0
( while true; do sleep 60; echo "  gpu $($Q)"; done ) &
TP=$!
timeout 1680 $BIN $M --material $W/benchmarks/coop/data/material.txt --assignments $W/benchmarks/coop/data/assignments.json --out-dir $OUT \
  --cells fork:2048:64:128,fork:8192:8:128,fork:8192:32:128,fork:8192:64:128,fork:16384:8:128,fork:16384:32:128,fork:16384:64:128,fork:32768:8:128,fork:32768:32:128,fork:32768:64:128 2>&1 | grep -E "COOP|rror|what\(\)|not inside|does not fit|too short" | cut -c1-1000
echo "exit ${PIPESTATUS[0]} $(date -Is) gpu $($Q)"
kill $TP 2>/dev/null
echo "end $(date -Is) gpu $($Q)"
