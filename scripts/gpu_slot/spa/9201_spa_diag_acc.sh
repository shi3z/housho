#!/bin/bash
# Diagnosis of the long-prompt limit failure of HOUSHO_MUSE_ATTN=tc (experimental kernel that fails the long-prompt limits):
# one-layer accuracy of every attention kernel against a float64 evaluation (synthetic K/V, three score widths, global
# and 2,048-window layer). ~13 GiB GPU, CPU reference on 8 threads, < 8 min. Not a timing: no cool-down.
set -u
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
BIN=$S/spa/bin/muse_attn_spa_bench.v9
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
nice -n 10 timeout 460 $BIN --sections acc 2>&1 | tee $S/spa/diag/acc.log
echo "EXIT ${PIPESTATUS[0]}"
echo "end $(date -Is) gpu $($Q)"
