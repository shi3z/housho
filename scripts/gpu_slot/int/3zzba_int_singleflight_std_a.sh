#!/bin/bash
# muse-int: single flight to standard, outstanding correctness checks (host tier under memory pressure with waiters; the 128-context cell with a full uncached run). tests/prefix_wait_test.cpp, greedy
# (identity checks), ring on. Sustained load; temperature and clock printed around every block.
S=/tmp/claude-1000/s/361883821474/scratchpad
BIN=$S/int/bin/prefix_wait_test.v17
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
cool() { for i in $(seq 60); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "cooled: $($Q)"; }
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_DECODE_BATCH=128
( while true; do sleep 30; echo "  during: $($Q)"; done ) &
TP=$!; trap "kill $TP 2>/dev/null" EXIT
cool
echo "=== pressure: pool 2 GiB + host tier 16 GiB, 24 contexts holding 2,415 tokens each, 16 contexts with the common prefix; page-table check, poisoned freed pages"
HOUSHO_NATIVE_KV_GIB=2 HOUSHO_KV_HOST_GIB=16 HOUSHO_MUSE_KV_CHECK=1 HOUSHO_KV_POISON=1 timeout 420 $BIN $M --only-sweep --n 16 --prefix 2415 --suffix 64 --gen 16 --chunk 1024 --ctx-per-seq 4096 --pressure 24 --deadline 180 2>&1 | grep -E "pressure|switch o|ok |FAIL|PREFIX|rror|what\(\)" | cut -c1-500
echo "exit ${PIPESTATUS[0]} $(date -Is) gpu $($Q)"
cool
echo "=== the same without a host tier, pool 12 GiB (everything fits): reference that the case itself is sound"
HOUSHO_NATIVE_KV_GIB=12 HOUSHO_MUSE_KV_CHECK=1 timeout 300 $BIN $M --only-sweep --n 16 --prefix 2415 --suffix 64 --gen 16 --chunk 1024 --ctx-per-seq 4096 --pressure 24 --deadline 180 2>&1 | grep -E "pressure|switch o|ok |FAIL|PREFIX|rror|what\(\)" | cut -c1-500
echo "exit ${PIPESTATUS[0]} $(date -Is) gpu $($Q)"
cool
echo "=== 128 contexts, prefix 2,415, FULL uncached run (the cell that was invalid in 3zza: deadline now 500 s)"
HOUSHO_NATIVE_KV_GIB=24 timeout 620 $BIN $M --only-sweep --prefix 2415 --suffix 64 --gen 16 --chunk 1024 --ctx-per-seq 4096 --sweep 128 --sweep-base-max 128 --deadline 500 2>&1 | grep -E "SWEEP|ok |note|FAIL|PREFIX|rror|what\(\)" | cut -c1-700
echo "exit ${PIPESTATUS[0]} $(date -Is) gpu $($Q)"
echo "end $(date -Is) gpu $($Q)"
