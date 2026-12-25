#!/bin/bash
# Muse Glimmer, HOUSHO_MUSE_GEMM=tc, HOUSHO_MUSE_ATTN=fast (branch muse-attn): teacher forcing against the references
# and against the run with the ref attention (expected: equal), chunk and batch invariance, greedy sample against
# the default's, fork / COW / eviction. ~19 GiB, < 10 min.
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
R=/home/shi3z/git/housho-ext/muse-study/ref
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
cool() { for i in $(seq 1 18); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "after waiting: $(date -Is) gpu $($Q)"; }
BIN=$S/attn/bin/muse_cuda_check.BINTAG
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
cool
HOUSHO_MUSE_GEMM=tc HOUSHO_MUSE_ATTN=fast nice -n 10 timeout 540 $BIN $M --ref $R --cpu $S/muse2 --out $S/attn/gpu --other $S/tc/gpu --gen-ref $S/tc/scalar_gen_ids.txt --sections tf,chunk,batch,gen,fork --gen 200 2>&1 | tee $S/attn/log/core_BINTAG.log
echo "EXIT ${PIPESTATUS[0]}"
echo "end $(date -Is) gpu $($Q)"
