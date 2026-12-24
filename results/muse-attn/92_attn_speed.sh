#!/bin/bash
# Muse Glimmer, HOUSHO_MUSE_GEMM=tc: speed section (prompt chunks, decode steps of 1 .. 64 sequences at context
# about 1,000, breakdown) with HOUSHO_MUSE_ATTN=fast. ~19 GiB, < 10 min (the binary waits up to 5 min for <= 68 C).
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
R=/home/shi3z/git/housho-ext/muse-study/ref
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
BIN=$S/attn/bin/muse_cuda_check.BINTAG
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
HOUSHO_MUSE_GEMM=tc HOUSHO_MUSE_ATTN=fast nice -n 10 timeout 600 $BIN $M --ref $R --cpu $S/muse2 --gen-ref $S/tc/scalar_gen_ids.txt --sections gen,speed --gen 200 2>&1 | tee $S/attn/log/speed_BINTAG.log
echo "EXIT ${PIPESTATUS[0]}"
echo "end $(date -Is) gpu $($Q)"
