#!/bin/bash
# RE-RUN with HOUSHO_PREFIX_WAIT_PROGRESS=1 (binary v23): in 3zzbb the 7 waiters gave up after the fixed 60 s bound while the creator needed 135+ s for 64K, all 8 then evaluated the prefix in parallel and the 600 s deadline passed.
# muse-int: single flight to standard, outstanding correctness checks (64K common prefix: 64,000 tokens + suffix + 16 generated = 64,084 positions, inside the 65,536 validated against the reference). tests/prefix_wait_test.cpp, greedy
# (identity checks), ring on. Sustained load; temperature and clock printed around every block.
S=/tmp/claude-1000/s/361883821474/scratchpad
BIN=$S/int/bin/prefix_wait_test.v23
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
cool() { for i in $(seq 60); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "cooled: $($Q)"; }
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_DECODE_BATCH=128 HOUSHO_PREFIX_WAIT_PROGRESS=1
( while true; do sleep 30; echo "  during: $($Q)"; done ) &
TP=$!; trap "kill $TP 2>/dev/null" EXIT
# 8 and 64 contexts; uncached comparison: the first context only (64 x 64K uncached = 218 GB of K/V does not fit; a
# full uncached run of 8 would be 512K rows at 64K positions, about 25 minutes). With sharing: 3.4 GB + 3 pages per context.
# Stated: up to 22 minutes.
cool
echo "=== prefix 64000"
HOUSHO_NATIVE_KV_GIB=48 timeout 1260 $BIN $M --only-sweep --prefix 64000 --suffix 64 --gen 16 --chunk 1024 --ctx-per-seq 65536 --sweep 8,64 --sweep-base-max 0 --base-n 1 --deadline 600 2>&1 | grep -E "SWEEP|ok |note|FAIL|PREFIX|rror|what\(\)" | cut -c1-700
echo "exit ${PIPESTATUS[0]} $(date -Is) gpu $($Q)"
echo "end $(date -Is) gpu $($Q)"
