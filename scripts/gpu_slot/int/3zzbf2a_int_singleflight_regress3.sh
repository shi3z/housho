#!/bin/bash
# muse-int 25c9dad (binary v27): single flight OWNERSHIP, GPU regression with the DEFAULTS (nothing set: Muse default on).
# (a) whole case list incl. the ownership cases on the virtual clock (creator advances / cancelled / stands still /
#     all waiters cancelled / all cancelled), strict page table and poison;
# (a-old) the same list with HOUSHO_PREFIX_WAIT_TEST_OLD=1 (behaviour before the fix): the ownership checks are EXPECTED TO FAIL;
# (b) memory pressure (ring + host tier, 2 GiB pool); (c) 64K common prefix x 8, no variable set. Greedy. Stated: up to 45 minutes.
S=/tmp/claude-1000/s/361883821474/scratchpad
BIN=$S/int/bin/prefix_wait_test.v27
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_DECODE_BATCH=128
unset HOUSHO_PREFIX_WAIT HOUSHO_PREFIX_WAIT_PROGRESS HOUSHO_PREFIX_WAIT_MAX_S HOUSHO_PREFIX_WAIT_VCLOCK HOUSHO_PREFIX_WAIT_TEST_OLD
cool() { for i in $(seq 60); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "cooled: $($Q)"; }
F='^case|^  [a-z]|FAIL|PREFIX|progress|takeovers|NOTE|rror|what\(\)'
cool; echo "=== (a) case list"
HOUSHO_NATIVE_KV_GIB=12 HOUSHO_MUSE_KV_CHECK=1 HOUSHO_KV_POISON=1 timeout 600 $BIN $M --n 16 --prefix 2415 --suffix 64 --gen 16 --chunk 1024 --ctx-per-seq 4096 2>&1 | grep -vE "^    backend" | grep -E "$F" | cut -c1-400
echo "exit ${PIPESTATUS[0]} gpu $($Q)"
cool; echo "=== (a2) case list, prefill chunk 128 (the prefix takes 19 passes, the bound of the ownership cases is 5)"
HOUSHO_NATIVE_KV_GIB=12 HOUSHO_MUSE_KV_CHECK=1 HOUSHO_KV_POISON=1 timeout 600 $BIN $M --n 16 --prefix 2415 --suffix 64 --gen 16 --chunk 128 --ctx-per-seq 4096 2>&1 | grep -vE "^    backend" | grep -E "$F" | cut -c1-400
echo "exit ${PIPESTATUS[0]} gpu $($Q)"
cool; echo "=== (a-old) case list, behaviour before the fix (ownership checks expected to FAIL)"
HOUSHO_PREFIX_WAIT_TEST_OLD=1 HOUSHO_NATIVE_KV_GIB=12 timeout 600 $BIN $M --n 16 --prefix 2415 --suffix 64 --gen 16 --chunk 128 --ctx-per-seq 4096 2>&1 | grep -vE "^    backend" | grep -E "ownership|handovers|FAIL|PREFIX|NOTE|rror|what\(\)" | cut -c1-400
echo "exit ${PIPESTATUS[0]} (1 expected) gpu $($Q)"
cool; echo "=== (b) memory pressure, host tier"
HOUSHO_NATIVE_KV_GIB=2 HOUSHO_KV_HOST_GIB=16 HOUSHO_MUSE_KV_CHECK=1 HOUSHO_KV_POISON=1 timeout 420 $BIN $M --only-sweep --n 16 --prefix 2415 --suffix 64 --gen 16 --chunk 1024 --ctx-per-seq 4096 --pressure 24 --deadline 180 2>&1 | grep -E "pressure|switch o|ok |FAIL|PREFIX|rror|what\(\)" | cut -c1-500
echo "exit ${PIPESTATUS[0]} gpu $($Q)"
cool; echo "=== (c) 64K x 8, defaults"
HOUSHO_NATIVE_KV_GIB=48 timeout 700 $BIN $M --only-sweep --prefix 64000 --suffix 64 --gen 16 --chunk 1024 --ctx-per-seq 65536 --sweep 8 --sweep-base-max 0 --base-n 1 --deadline 600 2>&1 | grep -E "SWEEP|ok |note|FAIL|PREFIX|rror|what\(\)" | cut -c1-700
echo "exit ${PIPESTATUS[0]} gpu $($Q)"
echo "end $(date -Is) gpu $($Q)"
