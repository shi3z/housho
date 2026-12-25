#!/bin/bash
# (re-run of 912 with a bench that reports a forced form that cannot run instead of failing)
# The engine's tensor-core attention (HOUSHO_MUSE_ATTN=tc) in the one-layer microbenchmark: every form against fast
# and flash on decode rows and prompt chunks (positions 2K..32K), global and 2,048-window layers; a row alone against
# the same row among decode rows and in prompt chunks. ~12 GiB, < 10 min.
set -u
S=/tmp/claude-1000/s/361883821474/scratchpad
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
cool() { for i in $(seq 1 12); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "after waiting: $(date -Is) gpu $($Q)"; }
BIN=$S/spa/bin/muse_attn_spa_bench.v8
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
cool
nice -n 10 timeout 560 $BIN --sections tci --max-seconds 300 2>&1 | tee $S/spa/log/tci2.log
echo "EXIT ${PIPESTATUS[0]}"
echo "end $(date -Is) gpu $($Q)"
