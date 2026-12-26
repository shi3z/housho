#!/bin/bash
# muse-int 25c9dad (binary v27): single flight OWNERSHIP on the GPU, re-run of the virtual-clock cases of 3zzbf2a.
# In 3zzbf2a the ownership cases did not exercise the hand-over: with HOUSHO_NATIVE_BATCH=1024 the creator finishes the
# 2,415-token prefix in 3 passes (the test's --chunk does not bound a context that prefills alone), so the cancel / stall
# arrived after the prefix was parked (takeovers 0, hand-overs 0: a flaw of the test set-up, not a wrong result).
# Here the pass is 128 rows, so the prefix takes 19 passes and the bound of 5 passes is exceeded before the action.
# (a) case list, defaults; (a-old) HOUSHO_PREFIX_WAIT_TEST_OLD=1, ownership checks EXPECTED TO FAIL. Greedy. Stated: up to 25 minutes.
S=/tmp/claude-1000/s/361883821474/scratchpad
BIN=$S/int/bin/prefix_wait_test.v27
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
export HOUSHO_NATIVE_BATCH=128 HOUSHO_DECODE_BATCH=128
unset HOUSHO_PREFIX_WAIT HOUSHO_PREFIX_WAIT_PROGRESS HOUSHO_PREFIX_WAIT_MAX_S HOUSHO_PREFIX_WAIT_VCLOCK HOUSHO_PREFIX_WAIT_TEST_OLD
cool() { for i in $(seq 60); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "cooled: $($Q)"; }
cool; echo "=== (a) case list, 128 rows per pass"
HOUSHO_NATIVE_KV_GIB=12 HOUSHO_MUSE_KV_CHECK=1 HOUSHO_KV_POISON=1 timeout 600 $BIN $M --n 16 --prefix 2415 --suffix 64 --gen 16 --chunk 128 --ctx-per-seq 4096 2>&1 | grep -vE "^    backend" | grep -E "^case|^  [a-z]|FAIL|PREFIX|progress|takeovers|NOTE|rror|what\(\)" | cut -c1-400
echo "exit ${PIPESTATUS[0]} gpu $($Q)"
cool; echo "=== (a-old) the same, behaviour before the fix (ownership checks expected to FAIL)"
HOUSHO_PREFIX_WAIT_TEST_OLD=1 HOUSHO_NATIVE_KV_GIB=12 timeout 600 $BIN $M --n 16 --prefix 2415 --suffix 64 --gen 16 --chunk 128 --ctx-per-seq 4096 2>&1 | grep -vE "^    backend" | grep -E "ownership|handovers|FAIL|PREFIX|NOTE|rror|what\(\)" | cut -c1-400
echo "exit ${PIPESTATUS[0]} (1 expected) gpu $($Q)"
echo "end $(date -Is) gpu $($Q)"
