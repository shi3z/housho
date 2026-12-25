#!/bin/bash
# Muse Glimmer, HOUSHO_MUSE_GEMM=tc, HOUSHO_MUSE_ATTN=fast: prompt chunks up to 32,768 positions, decode steps of
# 1 .. 64 forks at 8,192 and 32,768 positions, with breakdown. ~21 GiB, < 11 min.
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
R=/home/shi3z/git/housho-ext/muse-study/ref
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
cool() { for i in $(seq 1 12); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "after waiting: $(date -Is) gpu $($Q)"; }
BIN=$S/attn/bin/muse_cuda_check.BINTAG
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
cool
HOUSHO_MUSE_GEMM=tc HOUSHO_MUSE_ATTN=fast nice -n 10 timeout 540 $BIN $M --ref $R --cpu $S/muse2 --sections ctx 2>&1 | tee $S/attn/log/ctx_BINTAG.log
echo "EXIT ${PIPESTATUS[0]}"
echo "end $(date -Is) gpu $($Q)"
