#!/bin/bash
# muse-int: single-flight prefix prefill (HOUSHO_PREFIX_WAIT=1) on the GPU, tests/prefix_wait_test.cpp:
# 1. the cases (creator cancelled / released / paused, timeout, no snapshot, negative keys) with 16 contexts, greedy,
#    prefix 2,415 tokens (crosses the 2,048 window with the suffix), ring on, page-table check, poisoned freed pages
# 2. sweep 8, 32, 128 simultaneous submissions, each also with the switch off (measured base)
# Sustained load, not a cool short run. About 15 minutes.
S=/tmp/claude-1000/s/361883821474/scratchpad
BIN=$S/int/bin/prefix_wait_test.v8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
cool() { for i in $(seq 60); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "cooled: $($Q)"; }
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_DECODE_BATCH=128
cool
echo "=== cases, 16 contexts"
HOUSHO_NATIVE_KV_GIB=12 HOUSHO_MUSE_KV_CHECK=1 HOUSHO_KV_POISON=1 timeout 500 $BIN $M --n 16 --prefix 2415 --suffix 64 --gen 16 --chunk 1024 --ctx-per-seq 4096 2>&1 | grep -vE "^    backend" | cut -c1-400
echo "exit ${PIPESTATUS[0]} $(date -Is) gpu $($Q)"
cool
echo "=== sweep 8, 32, 128 with measured base"
HOUSHO_NATIVE_KV_GIB=24 timeout 700 $BIN $M --only-sweep --prefix 2415 --suffix 64 --gen 16 --chunk 1024 --ctx-per-seq 4096 --sweep 8,32,128 --sweep-base-max 128 2>&1 | grep -E "SWEEP|FAIL|ok|PREFIX|error|what\(\)" | cut -c1-500
echo "exit ${PIPESTATUS[0]} $(date -Is) gpu $($Q)"
echo "end $(date -Is) gpu $($Q)"
