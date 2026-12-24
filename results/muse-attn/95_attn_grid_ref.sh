#!/bin/bash
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
R=/home/shi3z/git/housho-ext/muse-study/ref
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
cool() { for i in $(seq 1 ${1:-18}); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "after waiting: $(date -Is) gpu $($Q)"; }
BIN=$S/attn/bin/muse_cuda_check.v3
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
# Muse Glimmer, tc products, the default (ref) attention and separate norms: the same grid up to context 8,192 (the
# state before the attention work). < 10 min.
cool 12
HOUSHO_MUSE_GEMM=tc nice -n 10 timeout 540 $BIN $M --ref $R --cpu $S/muse2 --sections grid --grid-ctx 8192 2>&1 | tee $S/attn/log/grid_ref_v3.log
echo "EXIT ${PIPESTATUS[0]}"
echo "end $(date -Is) gpu $($Q)"
