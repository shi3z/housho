#!/bin/bash
# Muse Glimmer with the scalar kernel family, same binary as 75: speed numbers and step breakdown as the baseline
# (cool GPU). ~19 GiB, < 8 min.
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
R=/home/shi3z/git/housho-ext/muse-study/ref
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
cool() { for i in $(seq 1 60); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "after waiting: $(date -Is) gpu $($Q)"; }
BIN=$S/tc/bin/muse_cuda_check.tc2
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN; cool
HOUSHO_MUSE_GEMM=scalar nice -n 10 timeout 800 $BIN $M --ref $R --cpu $S/muse2 --out $S/tc/gpu_scalar --gen-ref $S/tc/scalar_gen_ids.txt --sections speed --gen 8 2>&1 | tee $S/tc/gpu_scalar/speed.log
echo "EXIT ${PIPESTATUS[0]}"
echo "end $(date -Is) gpu $($Q)"
