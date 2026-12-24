#!/bin/bash
# muse-int: single-flight prefix grid (HOUSHO_PREFIX_WAIT=1 against the switch off), tests/prefix_wait_test.cpp --only-sweep.
# Prefix 8K and 16K x 1, 8, 32, 64, 128, 256 contexts. Full base up to 8 (8K) / 1 (16K) contexts, above: the first 4 / 2 contexts (pruned for time, not for memory). About 18 minutes.
# Per cell: evaluations of the common prefix, prompt tokens not evaluated, time until all started, TTFT p50/p95/max,
# pool bytes and sharing, replies equal to the uncached (switch-off) run. Greedy (a numerical check). Sustained load:
# the times are hot-GPU times; temperature and clock are printed around every block.
S=/tmp/claude-1000/s/361883821474/scratchpad
BIN=$S/int/bin/prefix_wait_test.v14
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
cool() { for i in $(seq 60); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "cooled: $($Q)"; }
block() { # label, timeout s, arguments
  local label=$1 lim=$2; shift 2
  cool
  echo "=== $label"
  timeout $lim $BIN $M --only-sweep --suffix 64 --gen 16 --chunk 1024 "$@" 2>&1 | grep -E "SWEEP|FAIL|harness|PREFIX|rror|what\(\)" | cut -c1-700
  echo "exit ${PIPESTATUS[0]} $(date -Is) gpu $($Q)"
}
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_DECODE_BATCH=128 HOUSHO_NATIVE_KV_GIB=48 HOUSHO_DUP_CENSUS=1
block "prefix 8192" 540 --prefix 8192 --ctx-per-seq 8448 --sweep 1,8,32,64,128,256 --sweep-base-max 8 --base-n 4 --deadline 400
block "prefix 16384" 600 --prefix 16384 --ctx-per-seq 16640 --sweep 1,8,32,64,128,256 --sweep-base-max 1 --base-n 2 --deadline 500
echo "end $(date -Is) gpu $($Q)"
