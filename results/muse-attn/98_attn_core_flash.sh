#!/bin/bash
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
R=/home/shi3z/git/housho-ext/muse-study/ref
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
cool() { for i in $(seq 1 ${1:-18}); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "after waiting: $(date -Is) gpu $($Q)"; }
BIN=$S/attn/bin/muse_cuda_check.v4
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
# Muse Glimmer (branch muse-attn), tc products, HOUSHO_MUSE_ATTN=fast + HOUSHO_MUSE_NORM=fused: references, equality with
# the ref-attention run, chunk/batch invariance, greedy sample, fork/COW/eviction; then 2,048-row chunks. < 8 min.
HOUSHO_MUSE_GEMM=tc HOUSHO_MUSE_ATTN=flash HOUSHO_MUSE_NORM=fused nice -n 10 timeout 360 $BIN $M --ref $R --cpu $S/muse2 --out $S/attn/gpu_flash --other $S/tc/gpu --gen-ref $S/tc/scalar_gen_ids.txt --sections tf,chunk,batch,gen,fork --gen 200 2>&1 | tee $S/attn/log/core_flash_v4.log
echo "end $(date -Is) gpu $($Q)"
