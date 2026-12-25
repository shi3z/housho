#!/bin/bash
# The production dispatch of the tc linear kernels (stored blocks and tile layout) on the five matrix shapes of layer 0, 17 token counts. ~2 GiB, ~5 min.
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
R=/home/shi3z/git/housho-ext/muse-study/ref
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
cool() { for i in $(seq 1 60); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "after waiting: $(date -Is) gpu $($Q)"; }
BIN=$S/tc/bin/muse_gemm_bench.v22
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN; cool
nice -n 10 timeout 840 $BIN $M --dispatch blk.0.ffn_up.weight blk.0.ffn_down.weight blk.0.attn_q.weight blk.0.attn_output.weight blk.0.attn_k.weight
echo "EXIT $?"
echo "end $(date -Is) gpu $($Q)"
