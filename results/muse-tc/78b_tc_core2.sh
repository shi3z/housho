#!/bin/bash
# Muse Glimmer, Tensor-Core kernel family with the new dispatch (large tiling, block terms; branch muse-tc): teacher
# forcing against reference B and against the earlier tc run (expected: identical bits); chunk and batch invariance. ~19 GiB, < 10 min.
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
R=/home/shi3z/git/housho-ext/muse-study/ref
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
cool() { for i in $(seq 1 60); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "after waiting: $(date -Is) gpu $($Q)"; }
BIN=$S/tc/bin/muse_cuda_check.tc4
rm -f $S/tc/gpu2/core.ok
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
HOUSHO_MUSE_GEMM=tc nice -n 10 timeout 780 $BIN $M --ref $R --cpu $S/muse2 --out $S/tc/gpu2 --other $S/tc/gpu --sections tf,chunk,batch 2>&1 | tee $S/tc/gpu2/core.log
echo "EXIT ${PIPESTATUS[0]}"
top1=$(grep -m1 "GPU vs reference B" $S/tc/gpu2/core.log | sed -n 's/.*top-1 *\([0-9.]*\) %.*/\1/p')
if [ -n "$top1" ] && awk "BEGIN { exit !($top1 >= 97) }"; then echo ok > $S/tc/gpu2/core.ok; echo "CORE OK (top-1 of the first prompt $top1 %)"; else echo "CORE NOT OK (top-1 '$top1')"; fi
echo "end $(date -Is) gpu $($Q)"
