#!/bin/bash
# Muse Glimmer with the Tensor-Core kernel family: greedy generation against the scalar family's sample, fork, and
# first speed numbers with the step breakdown on a cool GPU. ~19 GiB, < 8 min.
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
R=/home/shi3z/git/housho-ext/muse-study/ref
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
cool() { for i in $(seq 1 60); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "after waiting: $(date -Is) gpu $($Q)"; }
BIN=$S/tc/bin/muse_cuda_check.tc2
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
if [ ! -f $S/tc/gpu/core.ok ]; then echo "SKIPPED: the core check (74) did not pass"; exit 4; fi
cool
HOUSHO_MUSE_GEMM=tc nice -n 10 timeout 420 $BIN $M --ref $R --cpu $S/muse2 --out $S/tc/gpu --gen-ref $S/tc/scalar_gen_ids.txt --sections gen,fork,speed --gen 200 2>&1 | tee $S/tc/gpu/gen_speed.log
echo "EXIT ${PIPESTATUS[0]}"
if grep -q "MUSE_GEMM_BENCH OK" $S/gpu_slot.done/73_tc_gemm_bench3.sh.log 2>/dev/null; then
  echo "==== second run: HOUSHO_MUSE_TC_BIG=1 (large tiling in the dispatch)  $(date -Is)"; cool
  HOUSHO_MUSE_GEMM=tc HOUSHO_MUSE_TC_BIG=1 nice -n 10 timeout 300 $BIN $M --ref $R --cpu $S/muse2 --out $S/tc/gpu_big --gen-ref $S/tc/scalar_gen_ids.txt --sections speed --gen 159 2>&1 | tee $S/tc/gpu_big/speed.log
  echo "EXIT ${PIPESTATUS[0]}"
else echo "second run (large tiling) skipped"; fi
echo "end $(date -Is) gpu $($Q)"
