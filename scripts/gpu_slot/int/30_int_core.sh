#!/bin/bash
# Muse Glimmer, branch muse-int (muse-tc + muse-attn + muse-diag + sched-dev merged): the combined configuration
# HOUSHO_MUSE_GEMM=tc (tile layout) + HOUSHO_MUSE_ATTN=fast against reference B on the three prompts, against the
# tc + reference-attention run of the same binary (expected: identical bits), chunk / batch invariance, greedy sample,
# fork / COW / eviction. ~19 GiB, < 12 min.
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
R=/home/shi3z/git/housho-ext/muse-study/ref
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
BIN=$S/int/bin/muse_cuda_check.v1
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
echo "######## A: tc products + REFERENCE attention (teacher forcing only)"
HOUSHO_MUSE_GEMM=tc HOUSHO_MUSE_ATTN=ref nice -n 10 timeout 240 $BIN $M --ref $R --cpu $S/muse2 --out $S/int/gpu_ref --sections tf 2>&1 | tee $S/int/log/core_ref.log
echo "EXIT ${PIPESTATUS[0]}"
echo "######## B: tc products + FAST attention (--other: run A)"
HOUSHO_MUSE_GEMM=tc HOUSHO_MUSE_ATTN=fast nice -n 10 timeout 420 $BIN $M --ref $R --cpu $S/muse2 --out $S/int/gpu_fast --other $S/int/gpu_ref --gen-ref $S/tc/scalar_gen_ids.txt --sections tf,chunk,batch,gen,fork --gen 200 2>&1 | tee $S/int/log/core_fast.log
echo "EXIT ${PIPESTATUS[0]}"
for n in short chat957 long2675; do cmp $S/int/gpu_ref/$n.gpu.json.last.f32 $S/int/gpu_fast/$n.gpu.json.last.f32 && echo "LAST-POSITION LOGITS $n: fast == ref attention, byte-identical"; cmp -s $S/int/gpu_ref/$n.gpu.json $S/int/gpu_fast/$n.gpu.json && echo "TOP DUMP OF EVERY POSITION $n: byte-identical" || echo "TOP DUMP $n: files differ"; done
echo "end $(date -Is) gpu $($Q)"
