#!/bin/bash
# Shared-prefix attention microbenchmark (branch muse-spa): smoke run 4 (after the fixes: no lane-dependent branch around mma, launch errors checked, no 16-warp blocks, poisoned workspaces).
# smoke runs stopped in it; then grid cells and the invariance section). ~7 GiB, < 6 min.
set -u
S=/tmp/claude-1000/s/361883821474/scratchpad
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
cool() { for i in $(seq 1 18); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "after waiting: $(date -Is) gpu $($Q)"; }
BIN=$S/spa/bin/muse_attn_spa_bench.v4
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
cool
nice -n 10 timeout 60 $BIN --sections prefill,agents --trace 1 --max-seconds 40 2>&1 | tee $S/spa/log/smoke4a.log
echo "EXIT ${PIPESTATUS[0]}"
nice -n 10 timeout 120 $BIN --sections grid,invar --wide 1 --batch 16 --prefix 2048 --suffix 512 --share 0,50,100 --max-seconds 100 2>&1 | tee $S/spa/log/smoke4b.log
echo "EXIT ${PIPESTATUS[0]}"
echo "end $(date -Is) gpu $($Q)"
