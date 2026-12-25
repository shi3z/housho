#!/bin/bash
# The engine's tensor-core attention with the new launch rule (4 warps + cp.async for decode-sized steps): every form
# against the automatic one, fast and flash, one layer; row invariance again with this binary. ~12 GiB, < 10 min.
# (experimental kernel that fails the long-prompt limits). DRY=1: files only.
set -u
S=/tmp/claude-1000/s/361883821474/scratchpad
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
cool() { for i in $(seq 1 12); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "after waiting: $(date -Is) gpu $($Q)"; }
BIN=$S/spa/bin/muse_attn_spa_bench.v10
mkdir -p $S/spa/log
[ -x $BIN ] || { echo "missing file"; exit 3; }
[ -n "${DRY:-}" ] && { echo "dry run ok"; exit 0; }
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
cool
nice -n 10 timeout 560 $BIN --sections tci --max-seconds 300 2>&1 | tee $S/spa/log/tci3.log
echo "EXIT ${PIPESTATUS[0]}"
echo "end $(date -Is) gpu $($Q)"
