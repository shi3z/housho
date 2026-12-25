#!/bin/bash
# Second full run (binary v6: + cp.async forms, forked-prefill cells, share 97 %): the whole grid (batch 1..128 x prefix 2K..32K x suffix
# 128..8K x share 0..100 %), group sizes, prefill chunks, the agent shape, row invariance. ~12 GiB, < 15 min.
set -u
S=/tmp/claude-1000/s/361883821474/scratchpad
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
cool() { for i in $(seq 1 6); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "after waiting: $(date -Is) gpu $($Q)"; }
BIN=$S/spa/bin/muse_attn_spa_bench.v6
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
cool
nice -n 10 timeout 820 $BIN --sections forkpf,gsize,agents,prefill,invar,grid --max-seconds 720 2>&1 | tee $S/spa/log/full2.log
echo "EXIT ${PIPESTATUS[0]}"
echo "end $(date -Is) gpu $($Q)"
