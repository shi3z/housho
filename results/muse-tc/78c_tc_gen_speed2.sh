#!/bin/bash
# Muse Glimmer, Tensor-Core kernel family with the new dispatch: greedy sample against the scalar family, fork, and the
# speed grid (prompt chunks 256..2,048; 1..128 sequences) with the step breakdown on a cool GPU. ~20 GiB, < 15 min.
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
R=/home/shi3z/git/housho-ext/muse-study/ref
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
cool() { for i in $(seq 1 60); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "after waiting: $(date -Is) gpu $($Q)"; }
BIN=$S/tc/bin/muse_cuda_check.tc4
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
if [ ! -f $S/tc/gpu2/core.ok ]; then echo "SKIPPED: the core check (78b) did not pass"; exit 4; fi
cool
HOUSHO_MUSE_GEMM=tc nice -n 10 timeout 870 $BIN $M --ref $R --cpu $S/muse2 --out $S/tc/gpu2 --gen-ref $S/tc/scalar_gen_ids.txt --sections gen,fork,speed --gen 200 2>&1 | tee $S/tc/gpu2/gen_speed.log
echo "EXIT ${PIPESTATUS[0]}"
echo "end $(date -Is) gpu $($Q)"
