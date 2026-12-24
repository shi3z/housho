#!/bin/bash
# (re-run of 30_int_core on the build whose default is the ring K/V: HOUSHO_MUSE_KV_RING unset)
# Muse Glimmer, branch muse-int (muse-tc + muse-attn + muse-diag + sched-dev merged): the combined configuration
# HOUSHO_MUSE_GEMM=tc (tile layout) + HOUSHO_MUSE_ATTN=fast against reference B on the three prompts, against the
# tc + reference-attention run of the same binary (expected: identical bits), chunk / batch invariance, greedy sample,
# fork / COW / eviction. ~19 GiB, < 12 min.
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
R=/home/shi3z/git/housho-ext/muse-study/ref
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
BIN=$S/int/bin/muse_cuda_check.v7
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
echo "######## tc products + FAST attention, ring K/V by default (--other: the ring-off run of 30_int_core)"
mkdir -p $S/int/gpu_fast_ring
nice -n 10 timeout 600 $BIN $M --ref $R --cpu $S/muse2 --out $S/int/gpu_fast_ring --other $S/int/gpu_fast --gen-ref $S/tc/scalar_gen_ids.txt --sections tf,chunk,batch,gen,fork --gen 200 2>&1 | tee $S/int/log/core_fast_ring.log | grep -vE "^\s*$" | cut -c1-300 | tail -n 70
echo "EXIT ${PIPESTATUS[0]}"
grep -c "KV ring on" $S/int/log/core_fast_ring.log
for n in short chat957 long2675; do cmp $S/int/gpu_fast/$n.gpu.json.last.f32 $S/int/gpu_fast_ring/$n.gpu.json.last.f32 && echo "LAST-POSITION LOGITS $n: ring default == ring off, byte-identical"; cmp -s $S/int/gpu_fast/$n.gpu.json $S/int/gpu_fast_ring/$n.gpu.json && echo "TOP DUMPS $n: byte-identical"; done
echo "end $(date -Is) gpu $($Q)"
