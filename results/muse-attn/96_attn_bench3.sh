#!/bin/bash
# Muse attention kernels on synthetic K/V (branch muse-attn): ref vs the shapes of the fast kernel. ~7 GiB, < 9 min.
S=/tmp/claude-1000/s/361883821474/scratchpad
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
cool() { for i in $(seq 1 24); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "after waiting: $(date -Is) gpu $($Q)"; }
BIN=$S/attn/bin/muse_attn_bench.v3
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
cool
nice -n 10 timeout 560 $BIN 2>&1 | tee $S/attn/log/bench3.log
echo "EXIT ${PIPESTATUS[0]}"
echo "end $(date -Is) gpu $($Q)"
