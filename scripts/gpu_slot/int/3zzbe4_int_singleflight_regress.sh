#!/bin/bash
# muse-int: single flight, regression of the progress-based bound with the DEFAULTS (nothing set: Muse default on).
# tests/prefix_wait_test.cpp v24: (a) whole case list incl. the new cases (creator cancelled / released / paused under
# the short bound, advancing creator under the short bound) with strict page table and poison; (b) memory pressure
# (ring + host tier, 2 GiB pool) ; (c) 64K common prefix x 8 with no variable set. Greedy. Stated: up to 30 minutes.
S=/tmp/claude-1000/s/361883821474/scratchpad
BIN=$S/int/bin/prefix_wait_test.v24
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_DECODE_BATCH=128
unset HOUSHO_PREFIX_WAIT HOUSHO_PREFIX_WAIT_PROGRESS HOUSHO_PREFIX_WAIT_MAX_S
cool() { for i in $(seq 60); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "cooled: $($Q)"; }
cool; echo "=== (a) case list"
HOUSHO_NATIVE_KV_GIB=12 HOUSHO_MUSE_KV_CHECK=1 HOUSHO_KV_POISON=1 timeout 600 $BIN $M --n 16 --prefix 2415 --suffix 64 --gen 16 --chunk 1024 --ctx-per-seq 4096 2>&1 | grep -vE "^    backend" | grep -E "^case|^  [a-z]|FAIL|PREFIX|progress|takeovers|rror|what\(\)" | cut -c1-300
echo "exit ${PIPESTATUS[0]} gpu $($Q)"
cool; echo "=== (b) memory pressure, host tier"
HOUSHO_NATIVE_KV_GIB=2 HOUSHO_KV_HOST_GIB=16 HOUSHO_MUSE_KV_CHECK=1 HOUSHO_KV_POISON=1 timeout 420 $BIN $M --only-sweep --n 16 --prefix 2415 --suffix 64 --gen 16 --chunk 1024 --ctx-per-seq 4096 --pressure 24 --deadline 180 2>&1 | grep -E "pressure|switch o|ok |FAIL|PREFIX|rror|what\(\)" | cut -c1-500
echo "exit ${PIPESTATUS[0]} gpu $($Q)"
cool; echo "=== (c) 64K x 8, defaults"
HOUSHO_NATIVE_KV_GIB=48 timeout 700 $BIN $M --only-sweep --prefix 64000 --suffix 64 --gen 16 --chunk 1024 --ctx-per-seq 65536 --sweep 8 --sweep-base-max 0 --base-n 1 --deadline 600 2>&1 | grep -E "SWEEP|ok |note|FAIL|PREFIX|rror|what\(\)" | cut -c1-700
echo "exit ${PIPESTATUS[0]} gpu $($Q)"
echo "end $(date -Is) gpu $($Q)"
