#!/bin/bash
# Muse Glimmer with the Tensor-Core kernel family (HOUSHO_MUSE_GEMM=tc, branch muse-tc): teacher forcing against
# reference B, the CPU reference and the scalar family's run; chunking and batch invariance. ~19 GiB, < 10 min.
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
R=/home/shi3z/git/housho-ext/muse-study/ref
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
cool() { for i in $(seq 1 60); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "after waiting: $(date -Is) gpu $($Q)"; }
BIN=$S/tc/bin/muse_cuda_check.tc2
rm -f $S/tc/gpu/core.ok
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
HOUSHO_MUSE_GEMM=tc HOUSHO_MUSE_TC_STATS=1 nice -n 10 timeout 540 $BIN $M --ref $R --cpu $S/muse2 --out $S/tc/gpu --other $S/muse2/gpu --sections tf,chunk,batch 2>&1 | tee $S/tc/gpu/core.log
echo "EXIT ${PIPESTATUS[0]}"
top1=$(grep -m1 "GPU vs reference B" $S/tc/gpu/core.log | sed -n 's/.*top-1 *\([0-9.]*\) %.*/\1/p')
if [ -n "$top1" ] && awk "BEGIN { exit !($top1 >= 97) }"; then echo ok > $S/tc/gpu/core.ok; echo "CORE OK (top-1 of the first prompt $top1 %)"; else echo "CORE NOT OK (top-1 '$top1')"; fi
# the same with the large tiling in the dispatch, if the microbenchmark (73) found every tiling bit-identical:
# compared with the run above (--other): every difference must be exactly 0
if grep -q "MUSE_GEMM_BENCH OK" $S/gpu_slot.done/73_tc_gemm_bench3.sh.log 2>/dev/null && [ -f $S/tc/gpu/core.ok ]; then
  echo "==== second run: HOUSHO_MUSE_TC_BIG=1  $(date -Is) gpu $($Q)"
  HOUSHO_MUSE_GEMM=tc HOUSHO_MUSE_TC_BIG=1 nice -n 10 timeout 280 $BIN $M --ref $R --cpu $S/muse2 --out $S/tc/gpu_big --other $S/tc/gpu --sections tf 2>&1 | grep -vE "^    L[0-9]" | tee $S/tc/gpu_big/core.log
  echo "EXIT ${PIPESTATUS[0]}"
else echo "second run (large tiling) skipped"; fi
echo "end $(date -Is) gpu $($Q)"
