#!/bin/bash
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
R=/home/shi3z/git/housho-ext/muse-study/ref
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
cool() { for i in $(seq 1 ${1:-18}); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "after waiting: $(date -Is) gpu $($Q)"; }
BIN=$S/attn/bin/muse_cuda_check.v3
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
# The first 1,024-row prompt chunk with identical input: scalar products + ref attention, tc + ref, tc + fast (+ fused
# norms). Each run waits (inside) for <= 68 C up to 4 min. < 12 min.
HOUSHO_MUSE_GEMM=scalar nice -n 10 timeout 330 $BIN $M --ref $R --cpu $S/muse2 --sections pf 2>&1 | tee $S/attn/log/pf_scalar_ref.log
echo "EXIT ${PIPESTATUS[0]}"
HOUSHO_MUSE_GEMM=tc nice -n 10 timeout 180 $BIN $M --ref $R --cpu $S/muse2 --sections pf 2>&1 | tee $S/attn/log/pf_tc_ref.log
echo "EXIT ${PIPESTATUS[0]}"
HOUSHO_MUSE_GEMM=tc HOUSHO_MUSE_ATTN=fast HOUSHO_MUSE_ATTN_WS_MB=272 HOUSHO_MUSE_NORM=fused nice -n 10 timeout 150 $BIN $M --ref $R --cpu $S/muse2 --sections pf 2>&1 | tee $S/attn/log/pf_tc_fast.log
echo "EXIT ${PIPESTATUS[0]}"
echo "end $(date -Is) gpu $($Q)"
