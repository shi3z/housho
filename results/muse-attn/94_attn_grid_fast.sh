#!/bin/bash
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
R=/home/shi3z/git/housho-ext/muse-study/ref
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
cool() { for i in $(seq 1 ${1:-18}); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "after waiting: $(date -Is) gpu $($Q)"; }
BIN=$S/attn/bin/muse_cuda_check.v3
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
# Muse Glimmer, tc products, fast attention, fused norms: evaluation grid (prompt chunk sizes; decode 1..128 forks at
# contexts 2,048 .. 65,536) with components. ~24 GiB, < 11 min.
cool 12
HOUSHO_MUSE_GEMM=tc HOUSHO_MUSE_ATTN=fast HOUSHO_MUSE_ATTN_WS_MB=272 HOUSHO_MUSE_NORM=fused nice -n 10 timeout 560 $BIN $M --ref $R --cpu $S/muse2 --sections grid 2>&1 | tee $S/attn/log/grid_fast_v3.log
echo "EXIT ${PIPESTATUS[0]}"
echo "end $(date -Is) gpu $($Q)"
